"""generate_export_replay.py - EXPORT-SEEKING replay attack (examiner B3).

The arbitrary replay of Section 5.4 copies a real past state chosen without regard to
damage, so it barely moves the perceived export and does almost no harm. This variant is
the FAIR, damage-seeking counterpart: for each attack interval it replays, CAUSALLY (from a
PAST segment only), the genuine recorded segment with the HIGHEST real PCC export. The
forged state therefore reports a high export where the plant is not in fact exporting, which
pushes the operator's zero-export rule into needless curtailment. It stays on the operating
manifold and chi-squared-consistent (it is a genuine recorded state), so it is exactly as
hard to detect as the ordinary replay; the only change is that the source is chosen to
maximise forged export rather than at random. This lets the measurement path be compared
with the command path on the SAME footing: both aimed at damage.

Damage is computed under the SAME zero-export law as the rest of the study:
    export (kW) = -P_est_MW_Bus0 * 1000      (export_from_pcc; positive = exporting)
    needless curtailment on an attacked row = max(0, forged_export) - max(0, true_export)
    needless energy (kWh) = sum over attacked rows / 3600
i.e. the extra generation the operator sheds because the forged state overstates export.

Usage
-----
    python3 generate_export_replay.py <clean.csv> [--attack-frac 0.30]
        [--min-len 120 --max-len 1800] [--seed 42]
    # then, for detection:  python3 train_phase5.py <clean>_replay_export_labeled.csv --tag export --seeds 1

Authors: Ehsan Etesami and Mahsa Mirzaei, University of Genoa.
"""
import argparse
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clean_csv")
    ap.add_argument("--attack-frac", type=float, default=0.30)
    ap.add_argument("--min-len", type=int, default=120)
    ap.add_argument("--max-len", type=int, default=1800)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    clean = pd.read_csv(args.clean_csv)
    n = len(clean)
    state_cols = [c for c in STATE if c in clean.columns]
    rng = np.random.default_rng(args.seed)

    src_state = clean[state_cols].to_numpy(float)
    vtrue = clean[VBUS].to_numpy(float)
    # export (kW) = -P_est_MW_Bus0 * 1000
    export = -clean["P_est_MW_Bus0"].to_numpy(float) * 1000.0
    export_pos = np.maximum(0.0, export)
    # prefix sum of positive export for O(1) window sums
    pref = np.concatenate([[0.0], np.cumsum(export_pos)])

    col_at = {c: clean.columns.get_loc(c) for c in state_cols}
    out = clean.copy()
    out["Attack_Label"] = 0
    out["Atk_Replay_Offset"] = 0
    out["Atk_MaxVdev_pu"] = 0.0
    attacked = np.zeros(n, dtype=bool)
    target = int(args.attack_frac * n)

    # collect edits, apply once at the end (fast)
    edits = []  # (t0, L, s0)
    cov = 0
    guard = 0
    while cov < target and guard < target * 6:
        guard += 1
        L = int(rng.integers(args.min_len, args.max_len + 1))
        t0 = int(rng.integers(0, max(1, n - L)))
        if attacked[t0:t0 + L].any():
            continue
        # causal candidate sources: s0 in [0, t0-L] (segment ends at or before t0)
        hi = t0 - L
        if hi < 0:
            continue
        # window-mean export for every causal s0 in [0, hi], vectorised
        s = np.arange(0, hi + 1)
        wsum = pref[s + L] - pref[s]            # sum of positive export over [s, s+L)
        s0 = int(s[int(np.argmax(wsum))])        # export-seeking: highest-export past window
        edits.append((t0, L, s0))
        attacked[t0:t0 + L] = True
        cov += L

    # apply edits
    acol = out.columns.get_loc("Attack_Label")
    ocol = out.columns.get_loc("Atk_Replay_Offset")
    dcol = out.columns.get_loc("Atk_MaxVdev_pu")
    state_idx = [col_at[c] for c in state_cols]
    forged_export = export.copy()               # start from true; overwrite attacked rows
    for (t0, L, s0) in edits:
        out.iloc[t0:t0 + L, state_idx] = src_state[s0:s0 + L]
        dev = np.abs(vtrue[s0:s0 + L] - vtrue[t0:t0 + L]).max(axis=1)
        out.iloc[t0:t0 + L, acol] = 1
        out.iloc[t0:t0 + L, ocol] = s0 - t0
        out.iloc[t0:t0 + L, dcol] = np.round(dev, 5)
        forged_export[t0:t0 + L] = export[s0:s0 + L]   # replayed export

    outpath = args.clean_csv.replace(".csv", "_replay_export_labeled.csv")
    out.to_csv(outpath, index=False)

    atk = attacked
    # needless curtailment energy under the zero-export rule
    needless_kw = np.clip(np.maximum(0.0, forged_export) - np.maximum(0.0, export), 0.0, None)
    needless_kwh = float(needless_kw[atk].sum() / 3600.0)
    print(f"[i] wrote {outpath}  ({n:,} rows)")
    print(f"[i] attacked = {int(atk.sum()):,} ({atk.sum()/n*100:.1f}%) in {len(edits)} causal intervals (export-seeking source)")
    print(f"[i] forged export over attacked rows: mean={forged_export[atk].mean():.1f} kW  max={forged_export[atk].max():.1f} kW")
    print(f"[i] true  export over attacked rows: mean={export[atk].mean():.1f} kW  (feeder is export-light)")
    print(f"[i] NEEDLESS CURTAILMENT (zero-export law) = {needless_kwh:.2f} kWh over the 14 days")
    print(f"[i]   compare: command loud 586.9 kWh | command stealthy 4.66 kWh | off-manifold 515 kWh | ordinary replay ~0.1 kWh")
    if "Chi2_Bad_Data_Flag" in out.columns:
        a_flag = (out.loc[atk, "Chi2_Bad_Data_Flag"] == 1).mean() * 100 if atk.any() else 0
        c_flag = (out.loc[~atk, "Chi2_Bad_Data_Flag"] == 1).mean() * 100
        print(f"[i] chi2 flagged: clean={c_flag:.2f}%  attacked={a_flag:.2f}%  (export-seeking replay stays chi2-consistent)")


if __name__ == "__main__":
    main()
