"""Phase-5 (applied) — Level-2 COMMAND-integrity detection tied to the CCI/DSO curtailment damage.

The Level-2 attack forges or blocks the DSO's curtailment command (WMaxSptPct). A behavioural
IDS at the DSO/CCI monitoring layer flags a command that is INCONSISTENT with the observed grid
condition — exactly where IEC 62351 does not help (secure channel, compromised endpoint). We do
not just classify: we compute the curtailment ENERGY (kWh) the IDS saves.

Run it on either command-attack dataset:
  * NAIVE  (..._level2_command.csv, no Atk_Margin_pct): a TRIVIAL baseline — the forged/blocked
    command is grossly inconsistent with the grid (curtail with no export to justify it), so the
    detector catches it ~perfectly. This is the easy floor, NOT the headline.
  * STEALTHY (..._level2_stealthy.csv, has Atk_Margin_pct): the attacker manipulates the AMOUNT
    during a LEGITIMATE curtailment window by a margin. This is the HEADLINE result: the margin
    frontier (how subtle before it evades) AND the operational damage prevented at each margin.

Damage picture on this feeder: the large economic damage is the OVERT forged attack (it curtails
real PV during productive hours), which is also trivially caught. The STEALTHY command attack is
small here, because the feeder is export-light and genuine curtailment is rare, but it is still
caught in proportion to its size, and its damage would scale with PV penetration (future work).
The lasting scientific point is the defensibility ASYMMETRY: the legitimate command is a low-
dimensional deterministic function of the grid condition, so a consistency monitor resolves a
forgery once its effect exceeds the meter noise; the measurement path lives on a high-dimensional
manifold where a replay is far harder to separate.

Features (no leakage). Two monitors are provided:
  * dependent (default): the observed command WMax_attacked_pct + grid condition
    (Solar_Available, Total_Demand, BESS, Export_full).
  * independent (--independent, the version reported in the thesis): the ISSUED setpoint
    (WMax_honest_pct), an INDEPENDENT PCC meter (P_from_MW_Line0, reconstructed as the recorded
    PCC flow + the withheld PV response + 0.5 kW noise, so it never reflects the forged command),
    and Solar_Available_kW. Neither monitor sees the honest command on the attacked path, the
    labels, or the damage columns.

Usage
-----
    python3 phase5_applied.py <..._level2_command.csv | ..._level2_stealthy.csv> [--tag naive|stealthy]

Authors: Ehsan Etesami and Mahsa Mirzaei, University of Genoa.
"""
import sys, argparse, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

FEATS = ["WMax_attacked_pct", "Solar_Available_kW", "Total_Demand_kW",
         "BESS_Active_Power_kW", "Export_full_kW"]
# B4: operator-side monitor using ONLY inputs independent of the compromised controller -
# the ISSUED (honest) command the operator knows, an INDEPENDENT PCC meter (line-0 flow that,
# with --meter-from, reflects the plant's DELIVERED response: clean flow + withheld PV + meter
# noise), and the weather. It never reads the forged setpoint or forgeable plant telemetry.
FEATS_INDEP = ["WMax_honest_pct", "P_from_MW_Line0", "Solar_Available_kW"]
MARGIN_BINS = [(0, 2), (2, 5), (5, 10), (10, 20), (20, 40)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--independent", action="store_true",
                    help="B4: operator-side monitor with controller-independent inputs only")
    ap.add_argument("--meter-from", default=None,
                    help="CSV to pull the independent PCC meter P_from_MW_Line0 from (row-aligned), e.g. the clean Master")
    ap.add_argument("--max-depth", type=int, default=0, help="RF max depth (0=unlimited); bounds memory")
    args = ap.parse_args()
    tag = args.tag or os.path.basename(args.csv).replace(".csv", "")

    df = pd.read_csv(args.csv)
    if args.meter_from:
        m = pd.read_csv(args.meter_from, usecols=["P_from_MW_Line0"])
        assert len(m) == len(df), f"meter rows {len(m)} != data rows {len(df)} (alignment)"
        # C-4 FIX (6.4-A): the independent PCC meter must carry the DELIVERED (attacked) response,
        # not the clean flow. Under the one-shot consequence of cci_model (load and storage held
        # unchanged, the network not re-solved), withholding d_kW of PV raises the PCC import by
        # exactly d_kW. The per-row withheld power is the curtailment-damage energy over the 1 s
        # step scaled to kW: an over-curtailing (forged) command adds Energy_Lost_kWh, an under-
        # curtailing (blocked) one subtracts Excess_Export_kWh. Add the power meter's own noise
        # (0.5 kW = 5e-4 MW, the power-measurement standard deviation of Chapter 4). Honest rows
        # have zero damage, so their meter equals the clean flow plus noise, as it should.
        lost_kwh = df["Energy_Lost_kWh"].values if "Energy_Lost_kWh" in df.columns else np.zeros(len(df))
        exc_kwh = df["Excess_Export_kWh"].values if "Excess_Export_kWh" in df.columns else np.zeros(len(df))
        d_kw = (lost_kwh - exc_kwh) * 3600.0
        rng_m = np.random.default_rng(0)
        df["P_from_MW_Line0"] = (m["P_from_MW_Line0"].values + d_kw / 1000.0
                                 + rng_m.normal(0.0, 5e-4, len(df)))
        print(f"[i] merged independent meter P_from_MW_Line0 from {args.meter_from}, "
              f"carrying the delivered response (mean |delta| = {np.abs(d_kw).mean():.3f} kW)")
    _md = args.max_depth if args.max_depth and args.max_depth > 0 else None
    base = FEATS_INDEP if args.independent else FEATS
    feats = [c for c in base if c in df.columns]
    missing = [c for c in base if c not in df.columns]
    if missing: print(f"[!] MISSING columns (not in CSV): {missing}")
    if args.independent: print("[i] B4 INDEPENDENT monitor: inputs =", feats)
    y = (df["Command_Label"].values != "honest").astype(int)
    X = df[feats].astype(float).values
    n = len(df); itr = int(n * 0.80)
    has_margin = "Atk_Margin_pct" in df.columns and df["Atk_Margin_pct"].abs().sum() > 0
    print(f"[i] {n:,} rows (tag='{tag}') | features: {feats}")
    print(f"[i] labels: {pd.Series(df['Command_Label']).value_counts().to_dict()} | "
          f"mode: {'STEALTHY (margin frontier)' if has_margin else 'NAIVE (trivial baseline)'}")

    sc = StandardScaler().fit(X[:itr])
    ytr, yte = y[:itr], y[itr:]
    lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(X[:itr]), ytr)
    rf = RandomForestClassifier(n_estimators=200, max_depth=_md, class_weight="balanced", n_jobs=-1, random_state=0).fit(X[:itr], ytr)
    rf_pred = rf.predict(X[itr:]); rf_score = rf.predict_proba(X[itr:])[:, 1]
    lr_pred = lr.predict(sc.transform(X[itr:]))

    def line(name, pred, score):
        if len(set(yte)) > 1:
            print(f"  {name:14s} precision={precision_score(yte,pred,zero_division=0):.3f} "
                  f"recall={recall_score(yte,pred,zero_division=0):.3f} "
                  f"F1={f1_score(yte,pred,zero_division=0):.3f} AUC={roc_auc_score(yte,score):.3f}")
    print("\n[i] command-integrity detection (test set):")
    line("LogReg", lr_pred, lr.predict_proba(sc.transform(X[itr:]))[:, 1])
    line("RandomForest", rf_pred, rf_score)

    lab_te = df["Command_Label"].values[itr:]
    for cls in ("forged", "blocked"):
        m = lab_te == cls
        if m.sum():
            print(f"      caught {cls:8s}: {rf_pred[m].mean()*100:5.1f}%  ({int(m.sum())} events)")

    te = df.iloc[itr:].reset_index(drop=True)
    lost = te["Energy_Lost_kWh"].values if "Energy_Lost_kWh" in te else np.zeros(len(te))
    exc = te["Excess_Export_kWh"].values if "Excess_Export_kWh" in te else np.zeros(len(te))
    dmg = lost + exc                        # per-row curtailment damage (kWh)
    caught = rf_pred == 1

    # ---- HEADLINE: frontier vs the APPLIED curtailment change |dWMax| (stealthy only) ----
    # Bin by the setpoint change actually applied, |WMax_attacked - WMax_honest|, not by the
    # drawn margin. Over-curtail (forged) removes real PV and carries the subtle regime; under-
    # curtail (blocked) clips the setpoint to 100 (a loud signature) and is reported separately.
    frontier = {}
    clip_frac = None; under_caught = None; under_n = 0
    if has_margin:
        wh = df["WMax_honest_pct"].values[itr:]
        wa = df["WMax_attacked_pct"].values[itr:]
        dwm = wa - wh                                  # signed applied change to the setpoint
        admag = np.abs(dwm)                            # applied |dWMax| (percentage points)
        over = (yte == 1) & (dwm < 0)                  # over-curtail (forged)
        under = (yte == 1) & (dwm > 0)                 # under-curtail (blocked)
        under_n = int(under.sum())
        if under_n:
            clip_frac = round(float((wa[under] >= 99.999).mean() * 100), 1)
            under_caught = round(float(rf_pred[under].mean() * 100), 1)
        print("\n[i] FRONTIER vs applied |dWMax| (RF, test OVER-curtail rows): detection AND damage prevented")
        print(f"      {'|dWMax| %':>10s} {'n':>7s} {'caught%':>8s} {'damage kWh':>11s} {'prevented':>10s} {'%prev':>7s}")
        for lo, hi in MARGIN_BINS:
            mk = over & (admag >= lo) & (admag < hi)
            if not mk.sum():
                continue
            c = rf_pred[mk].mean() * 100
            d = dmg[mk].sum(); p = dmg[mk & caught].sum()
            pct = (p / d * 100) if d else 0.0
            frontier[f"{lo}-{hi}%"] = {"n": int(mk.sum()), "caught_pct": round(float(c), 1),
                                       "damage_kwh": round(float(d), 3), "prevented_kwh": round(float(p), 3),
                                       "pct_prevented": round(float(pct), 1)}
            print(f"      {f'{lo}-{hi}':>10s} {int(mk.sum()):>7d} {c:>7.1f}% {d:>10.3f} {p:>10.3f} {pct:>6.1f}%")
        if under_n:
            print(f"      [under-curtail/blocked] n={under_n} caught={under_caught}%  "
                  f"clipped to WMax=100: {clip_frac}%  (loud signature; small applied |dWMax|)")

    # ---- overall damage prevented ----
    tot, prev = dmg.sum(), dmg[caught].sum()
    print(f"\n[i] OPERATIONAL DAMAGE on the test window (command IDS protects the curtailment decision):")
    print(f"      total curtailment damage: without IDS = {tot:8.2f} kWh | "
          f"prevented = {prev:8.2f} kWh ({(prev/tot*100 if tot else 0):.1f}%)")

    out = {"tag": tag, "mode": "stealthy" if has_margin else "naive",
           "detection": {"precision": round(float(precision_score(yte, rf_pred, zero_division=0)), 4),
                         "recall": round(float(recall_score(yte, rf_pred, zero_division=0)), 4),
                         "f1": round(float(f1_score(yte, rf_pred, zero_division=0)), 4),
                         "auc": round(float(roc_auc_score(yte, rf_score)), 4) if len(set(yte)) > 1 else None},
           "caught_forged_pct": round(float(rf_pred[lab_te == "forged"].mean()*100), 1) if (lab_te == "forged").any() else None,
           "caught_blocked_pct": round(float(rf_pred[lab_te == "blocked"].mean()*100), 1) if (lab_te == "blocked").any() else None,
           "damage_total_kwh": round(float(tot), 2), "damage_prevented_kwh": round(float(prev), 2),
           "margin_frontier": frontier,
           "under_curtail": {"n": under_n, "caught_pct": under_caught, "clipped_to_100_pct": clip_frac}}
    json.dump(out, open(f"phase5_applied_{tag}.json", "w"), indent=1)

    # ---- figure ----
    if has_margin and frontier:
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
        keys = list(frontier.keys()); mids = [np.mean([float(x) for x in k[:-1].split("-")]) for k in keys]
        ax[0].plot(mids, [frontier[k]["caught_pct"] for k in keys], "o-", color="#1f4e79")
        ax[0].set_xlabel("applied |ΔWMax| (%)"); ax[0].set_ylabel("RF detection recall (%)")
        ax[0].set_title("(a) detection vs applied |ΔWMax|"); ax[0].set_ylim(0, 105)
        d = [frontier[k]["damage_kwh"] for k in keys]; rem = [frontier[k]["damage_kwh"]-frontier[k]["prevented_kwh"] for k in keys]
        x = np.arange(len(keys))
        ax[1].bar(x, d, color="#c0c0c0", label="without IDS"); ax[1].bar(x, rem, color="#7a1f2b", label="remaining with IDS")
        ax[1].set_xticks(x); ax[1].set_xticklabels(keys, rotation=30, fontsize=8)
        ax[1].set_xlabel("applied |ΔWMax| (%)"); ax[1].set_ylabel("curtailment damage (kWh)")
        ax[1].set_title("(b) damage prevented vs applied |ΔWMax|"); ax[1].legend(frameon=False, fontsize=8)
        fig.suptitle(f"Level-2 command IDS: detection vs applied curtailment change [{tag}]", fontweight="bold", y=1.04)
    else:
        fig, ax0 = plt.subplots(figsize=(5.6, 4))
        ax0.bar([0, 1], [tot, tot - prev], width=0.5, color=["#c0c0c0", "#7a1f2b"])
        ax0.set_xticks([0, 1]); ax0.set_xticklabels(["without IDS", "remaining\nwith IDS"])
        ax0.set_ylabel("curtailment damage (kWh)"); ax0.set_title(f"Level-2 command IDS: damage prevented [{tag}]")
    fig.tight_layout()
    for e in ("png", "pdf"): fig.savefig(f"phase5_applied_{tag}.{e}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[i] wrote phase5_applied_{tag}.json and phase5_applied_{tag}.(png/pdf)")


if __name__ == "__main__":
    main()
