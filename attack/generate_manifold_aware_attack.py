"""Phase-4 (extension) — MANIFOLD-AWARE replay attack, for a harder Phase-5 evaluation.

The off-manifold physics-consistent attack is detected near-perfectly because its forged
state falls off the operating manifold the grid actually traverses. A smarter attacker
avoids that: a REPLAY attack reports, at the current time, a REAL electrical state the plant
had at a DIFFERENT (PAST) time. That state is on the manifold and chi-squared-consistent
(J~14), so per-row anomaly detectors fail. It is only detectable through (a) its inconsistency
with the independently-observed exogenous drivers at the current time (weather/load — the
attacker does not forge these), and (b) the temporal discontinuity at the interval edges.
Attacks are SUSTAINED (contiguous intervals), which is realistic and gives temporal models
a real signal.

Replay realism (causality):
  * default  : CAUSAL — the source segment ends before the attack starts (s0 + L <= t0), so
               only genuinely-recorded PAST states are replayed.
  * --match-tod : causal AND a whole number of days earlier, so the replayed state is from the
               SAME time-of-day (a smarter attacker that respects the daily cycle).
  * --noncausal : the old behaviour (source may be in the future); kept only for comparison.

Fast — no power flow; it copies real recorded states, all in NumPy.

Usage
-----
    python3 generate_manifold_aware_attack.py <clean.csv> [--attack-frac 0.30]
        [--min-len 120 --max-len 1800] [--min-gap-steps 3600] [--seed 42]
        [--match-tod | --noncausal]

Authors: Ehsan Etesami and Mahsa Mirzaei, University of Genoa.
"""
import sys, argparse
import numpy as np
import pandas as pd

STATE = ([f"V_est_pu_Bus{b}" for b in range(4)] + [f"Theta_est_deg_Bus{b}" for b in range(4)] +
         [f"P_est_MW_Bus{b}" for b in range(4)] + [f"Q_est_MVAR_Bus{b}" for b in range(4)] +
         [f"P_from_est_MW_Line{l}" for l in range(3)] + [f"Q_from_est_MVAR_Line{l}" for l in range(3)] +
         [f"Residual_v_bus{b}" for b in range(4)] + [f"Residual_p_bus{b}" for b in range(4)] +
         [f"Residual_q_bus{b}" for b in range(4)] + [f"Residual_p_line{l}" for l in range(3)] +
         [f"Residual_q_line{l}" for l in range(3)] + [f"Residual_va_bus{b}" for b in range(1, 4)] +
         ["Chi2_Statistic_J", "Chi2_Bad_Data_Flag"])
VBUS = [f"V_est_pu_Bus{b}" for b in range(4)]
DAY = 86400


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clean_csv")
    ap.add_argument("--attack-frac", type=float, default=0.30)
    ap.add_argument("--min-len", type=int, default=120, help="min attack interval length (steps)")
    ap.add_argument("--max-len", type=int, default=1800, help="max attack interval length (steps)")
    ap.add_argument("--min-gap-steps", type=int, default=3600, help="min |current - source| offset")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--match-tod", action="store_true",
                    help="replay a segment from a WHOLE NUMBER OF DAYS earlier (same time-of-day, causal)")
    ap.add_argument("--noncausal", action="store_true",
                    help="(comparison only) allow replaying future states, the old behaviour")
    args = ap.parse_args()

    clean = pd.read_csv(args.clean_csv)
    state_cols = [c for c in STATE if c in clean.columns]
    n = len(clean)
    rng = np.random.default_rng(args.seed)

    # work entirely in NumPy for speed, write back to the frame once at the end
    src_state = clean[state_cols].to_numpy()        # the pool of real recorded states
    dst_state = src_state.copy()                    # we overwrite attacked rows in place
    vtrue = clean[VBUS].to_numpy()
    lab = np.zeros(n, dtype=np.int8)
    offset = np.zeros(n, dtype=np.int32)
    maxdev = np.zeros(n, dtype=float)
    attacked = np.zeros(n, dtype=bool)

    target = int(args.attack_frac * n)
    cov = 0            # running attacked-row count (avoids O(n) attacked.sum() per loop)
    n_int = 0
    guard = 0
    while cov < target and guard < target * 4:
        guard += 1
        L = int(rng.integers(args.min_len, args.max_len + 1))
        t0 = int(rng.integers(0, max(1, n - L)))
        if attacked[t0:t0 + L].any():
            continue
        # ---- pick a REAL source segment of length L to replay into [t0:t0+L) ----
        s0 = None
        if args.match_tod:
            kmax = t0 // DAY                         # whole days available before t0
            if kmax >= 1:
                for _ in range(20):
                    cand = t0 - int(rng.integers(1, kmax + 1)) * DAY
                    if cand >= 0 and cand + L <= t0:
                        s0 = cand; break
        elif args.noncausal:
            for _ in range(20):                     # OLD behaviour (may be the future)
                cand = int(rng.integers(0, max(1, n - L)))
                if abs(cand - t0) >= args.min_gap_steps:
                    s0 = cand; break
        else:
            hi = t0 - L                             # CAUSAL: source ends before t0 (s0 + L <= t0)
            if hi >= 0:
                for _ in range(20):
                    cand = int(rng.integers(0, hi + 1))
                    if (t0 - cand) >= args.min_gap_steps:
                        s0 = cand; break
        if s0 is None:
            continue
        # replay: copy the real state segment [s0:s0+L) into [t0:t0+L)
        dst_state[t0:t0 + L] = src_state[s0:s0 + L]
        maxdev[t0:t0 + L] = np.round(np.abs(vtrue[s0:s0 + L] - vtrue[t0:t0 + L]).max(axis=1), 5)
        lab[t0:t0 + L] = 1
        offset[t0:t0 + L] = s0 - t0
        attacked[t0:t0 + L] = True
        cov += L
        n_int += 1

    out = clean.copy()
    out[state_cols] = dst_state
    out["Attack_Label"] = lab.astype(int)
    out["Atk_Replay_Offset"] = offset
    out["Atk_MaxVdev_pu"] = maxdev

    mode = "time-of-day-matched (causal)" if args.match_tod else \
           ("NON-causal (future allowed)" if args.noncausal else "causal (past only)")
    suffix = "_replay_tod_labeled.csv" if args.match_tod else \
             ("_replay_noncausal_labeled.csv" if args.noncausal else "_replay_labeled.csv")
    outpath = args.clean_csv.replace(".csv", suffix)
    out.to_csv(outpath, index=False)

    a = out[out.Attack_Label == 1]
    print(f"[i] replay mode: {mode}")
    print(f"[i] wrote {outpath}  ({n:,} rows)")
    print(f"[i] attacked={len(a):,} ({len(a)/n*100:.1f}%) in {n_int} contiguous intervals")
    if len(a):
        print(f"[i] replay offset (source - current): min={int(a.Atk_Replay_Offset.min())}  "
              f"max={int(a.Atk_Replay_Offset.max())}  (all < 0 means past-only)")
        print(f"[i] replayed-state max-V deviation: mean={a.Atk_MaxVdev_pu.mean():.4f}  "
              f"p50={a.Atk_MaxVdev_pu.median():.4f}  max={a.Atk_MaxVdev_pu.max():.4f} pu")
        if "Chi2_Bad_Data_Flag" in out.columns:
            print(f"[i] chi2 flagged: clean={(out[out.Attack_Label==0].Chi2_Bad_Data_Flag==1).mean()*100:.2f}%  "
                  f"attacked={(a.Chi2_Bad_Data_Flag==1).mean()*100:.2f}%  (replay is chi2-consistent)")


if __name__ == "__main__":
    main()
