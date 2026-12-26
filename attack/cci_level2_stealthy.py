"""Phase-4 (extension) — STEALTHY Level-2 command attack, for a harder Phase-5 command study.

The naive Level-2 attack curtails when there is NO reason (export <= cap), which a command-grid
consistency check catches trivially. A stealthy attacker instead manipulates the AMOUNT during a
LEGITIMATE curtailment window (export > cap, a real curtailment is warranted):

  * stealthy FORGED  : over-curtail  -> WMax_attacked = WMax_honest - margin   (looks like a
    stricter-than-needed but plausible curtailment) -> extra needless energy lost.
  * stealthy BLOCKED : under-curtail -> WMax_attacked = WMax_honest + margin   (partial
    compliance, not a glaring ignore) -> partial excess export.

The margin is drawn per event and recorded, giving a detection-vs-attack-strength axis (small
margin = subtle = hard to detect, like the manifold-aware measurement attack). Honest PF2 policy
= cap grid export at E_cap (static zero-export). Fast; no power flow. Output schema matches
cci_level2_attack.py so phase5_applied.py runs on it directly.

Usage
-----
    python3 cci_level2_stealthy.py <clean.csv> [--export-cap 0.0] [--attack-frac 0.5]
        [--min-margin 5 --max-margin 40] [--seed 42]

Authors: Ehsan Etesami and Mahsa Mirzaei, University of Genoa.
"""
import sys, argparse
import numpy as np
import pandas as pd
import cci_model


def detect_dt_hours(ts):
    try:
        t = pd.to_datetime(ts); d = t.diff().dropna().dt.total_seconds().median()
        if d and d > 0: return float(d) / 3600.0
    except Exception:
        pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clean_csv")
    ap.add_argument("--export-cap", type=float, default=0.0)
    ap.add_argument("--attack-frac", type=float, default=0.5, help="fraction of legitimate-curtailment rows attacked")
    ap.add_argument("--min-margin", type=float, default=5.0)
    ap.add_argument("--max-margin", type=float, default=40.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    use = ["Timestamp", "Solar_Available_kW", "Total_Demand_kW", "BESS_Active_Power_kW", "P_est_MW_Bus0"]
    with open(args.clean_csv) as f:
        header = f.readline().strip().split(",")
    df = pd.read_csv(args.clean_csv, usecols=[c for c in use if c in header])
    n = len(df)
    dt_h = detect_dt_hours(df["Timestamp"]) if "Timestamp" in df.columns else None
    if dt_h is None: dt_h = 1.0 / 3600.0

    PV = df["Solar_Available_kW"].to_numpy(float)
    Dem = df["Total_Demand_kW"].to_numpy(float)
    BESS = df["BESS_Active_Power_kW"].to_numpy(float) if "BESS_Active_Power_kW" in df.columns else np.zeros(n)
    Ecap = args.export_cap

    # TRUE PCC export (E = -P_est_Bus0 * 1000), one shared law with Level 1 and cci_model.
    export = cci_model.export_from_pcc(df["P_est_MW_Bus0"].to_numpy(float))
    wmax_honest, _pv_del = cci_model.curtail(export, PV, Ecap)
    legit = (wmax_honest < 99.999) & (PV > 0.5)        # legitimate curtailment windows

    rng = np.random.default_rng(args.seed)
    label = np.array(["honest"] * n, dtype=object)
    wmax_att = wmax_honest.copy()
    margin = np.zeros(n)

    idx = np.where(legit)[0]
    k = int(len(idx) * args.attack_frac)
    sel = rng.choice(idx, size=k, replace=False) if k else np.array([], int)
    m = rng.uniform(args.min_margin, args.max_margin, size=len(sel))
    is_forged = rng.random(len(sel)) < 0.5
    for j, i in enumerate(sel):
        margin[i] = m[j]
        if is_forged[j]:
            wmax_att[i] = max(0.0, wmax_honest[i] - m[j]); label[i] = "forged"
        else:
            wmax_att[i] = min(100.0, wmax_honest[i] + m[j]); label[i] = "blocked"

    pv_del_h = wmax_honest / 100.0 * PV
    pv_del_a = wmax_att / 100.0 * PV
    energy_lost = np.where(label == "forged", (pv_del_h - pv_del_a) * dt_h, 0.0)
    excess_exp = np.where(label == "blocked", (pv_del_a - pv_del_h) * dt_h, 0.0)

    out = pd.DataFrame({
        "Timestamp": df["Timestamp"] if "Timestamp" in df.columns else np.arange(n),
        "Solar_Available_kW": PV, "Total_Demand_kW": Dem, "BESS_Active_Power_kW": BESS,
        "Export_full_kW": np.round(export, 4),
        "WMax_honest_pct": np.round(wmax_honest, 2), "WMax_attacked_pct": np.round(wmax_att, 2),
        "Command_Label": label, "Atk_Margin_pct": np.round(margin, 2),
        "PV_delivered_honest_kW": np.round(pv_del_h, 4), "PV_delivered_attacked_kW": np.round(pv_del_a, 4),
        "Energy_Lost_kWh": np.round(energy_lost, 6), "Excess_Export_kWh": np.round(excess_exp, 6),
    })
    outpath = args.clean_csv.replace(".csv", "_level2_stealthy.csv")
    out.to_csv(outpath, index=False)
    a = out[out.Command_Label != "honest"]
    print(f"[i] wrote {outpath}  ({n:,} rows)")
    print(f"[i] legitimate-curtailment windows: {int(legit.sum()):,} | attacked: {len(a):,}")
    print(f"[i] labels: {out.Command_Label.value_counts().to_dict()}")
    print(f"[i] margin: {a.Atk_Margin_pct.min():.1f}%..{a.Atk_Margin_pct.max():.1f}%  "
          f"| forged lost={a.Energy_Lost_kWh.sum():.1f} kWh  blocked excess={a.Excess_Export_kWh.sum():.2f} kWh")


if __name__ == "__main__":
    main()
