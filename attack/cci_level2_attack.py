"""cci_level2_attack.py — Phase-4 Level-2: attack on the CCI COMMAND path (PF2 curtailment).

Level 1 forged the measurements the CCI reports UP to the DSO. Level 2 attacks the
curtailment command the DSO sends DOWN to the plant (WMaxSptPct, the active-power
limit %, 0-100). Two command-integrity attacks:

  A) FORGED curtailment  : attacker injects a curtailment the DSO never sent, during
     productive hours -> the plant is needlessly throttled -> ENERGY LOST (kWh).
     The forged setpoint is drawn from standard grid-code feed-in-management steps
     {0, 30, 60} % (CEI 0-16 PF2 allows continuous setpoints; these are the classic
     reference steps).
  B) BLOCKED curtailment : when the DSO legitimately curtails (here: to enforce a
     static zero-export limit, a real scheme for small DER), the attacker drops the
     command so the plant stays at 100% -> it injects power above the mandated cap
     -> EXCESS EXPORT / dispatch-limit violation (kWh).

Model (analytic power balance, same quantities as Phase 1; fast, vectorised, no
per-row power flow). Export to grid  E = PV + BESS - Demand  (kW, >0 = export).
Honest PF2 policy: if E > E_cap, curtail PV so that E = E_cap; else WMax = 100%.
Nothing in Phases 1-3 or the measurement dataset is touched; this is a new, additive
command-path model written to new files only.

Honesty note: this feeder never exceeds 1.0 pu and is export-light (surplus <=3 kW),
so the FORGED attack is the strong, grid-independent damage (energy loss), while the
BLOCKED attack's damage here is the over-injection beyond the mandated cap (modest in
this feeder, and growing with PV penetration / weaker grids).

Usage
-----
    python3 cci_level2_attack.py <clean.csv> [--export-cap 0.0] [--forged-steps 0,30,60]
        [--attack-frac 0.30] [--seed 42] [--min-pv 1.0] [--dt-seconds auto] [--plot]

Authors: Ehsan Etesami and Mahsa Mirzaei, University of Genoa.
"""
import sys, argparse
import numpy as np
import pandas as pd
import cci_model


def detect_dt_hours(ts):
    try:
        t = pd.to_datetime(ts)
        d = t.diff().dropna().dt.total_seconds().median()
        if d and d > 0:
            return float(d) / 3600.0, float(d)
    except Exception:
        pass
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clean_csv")
    ap.add_argument("--export-cap", type=float, default=0.0, help="legitimate export limit E_cap (kW); 0 = zero-export")
    ap.add_argument("--forged-steps", default="0,30,60", help="standard curtailment steps the attacker forges (%)")
    ap.add_argument("--attack-frac", type=float, default=0.30, help="fraction of productive rows hit by the FORGED attack")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-pv", type=float, default=1.0, help="min PV (kW) for a row to be 'productive' / forged-eligible")
    ap.add_argument("--dt-seconds", default="auto", help="timestep in seconds ('auto' = infer from Timestamp)")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    steps = [float(s) for s in args.forged_steps.split(",")]
    use = ["Timestamp", "Solar_Available_kW", "Total_Demand_kW", "BESS_Active_Power_kW", "P_est_MW_Bus0"]
    with open(args.clean_csv) as f:
        header = f.readline().strip().split(",")
    use = [c for c in use if c in header]
    df = pd.read_csv(args.clean_csv, usecols=use)
    n = len(df)

    # timestep
    if args.dt_seconds == "auto" and "Timestamp" in df.columns:
        dt_h, dt_s = detect_dt_hours(df["Timestamp"])
    else:
        dt_h, dt_s = (None, None)
    if dt_h is None:
        dt_s = 1.0 if args.dt_seconds == "auto" else float(args.dt_seconds)
        dt_h = dt_s / 3600.0
        print(f"[i] timestep: using {dt_s:.0f}s (could not infer from Timestamp)" if args.dt_seconds == "auto"
              else f"[i] timestep: {dt_s:.0f}s")
    else:
        print(f"[i] timestep inferred: {dt_s:.0f}s")

    PV  = df["Solar_Available_kW"].to_numpy(float)
    Dem = df["Total_Demand_kW"].to_numpy(float)
    BESS = df["BESS_Active_Power_kW"].to_numpy(float) if "BESS_Active_Power_kW" in df.columns else np.zeros(n)
    Ecap = args.export_cap

    # --- honest PF2 curtailment: cap the TRUE PCC export at E_cap (one shared law) ---
    # Export is the measured net reverse power at the PCC (E = -P_est_Bus0 * 1000),
    # identical to the Level-1 labeller and cci_model, NOT the lossless PV+BESS-Demand proxy.
    export_full = cci_model.export_from_pcc(df["P_est_MW_Bus0"].to_numpy(float))   # kW, >0 = export
    wmax_honest, pv_del_honest = cci_model.curtail(export_full, PV, Ecap)
    curtail_needed = wmax_honest < 99.999

    # --- assign attacks (reproducible) ---
    rng = np.random.default_rng(args.seed)
    label = np.array(["honest"] * n, dtype=object)
    wmax_att = wmax_honest.copy()

    # B) blocked: every legitimately-curtailed row is blocked (stays at 100%)
    blocked = curtail_needed
    label[blocked] = "blocked"
    wmax_att[blocked] = 100.0

    # A) forged: a random frac of productive, non-curtailed rows get a forged step
    forged_elig = (~curtail_needed) & (PV >= args.min_pv)
    idx = np.where(forged_elig)[0]
    k = int(len(idx) * args.attack_frac)
    forged_sel = rng.choice(idx, size=k, replace=False) if k else np.array([], int)
    label[forged_sel] = "forged"
    wmax_att[forged_sel] = rng.choice(steps, size=len(forged_sel))

    pv_del_att = wmax_att / 100.0 * PV

    # --- damages ---
    energy_lost = np.where(label == "forged", (pv_del_honest - pv_del_att) * dt_h, 0.0)   # kWh
    excess_exp  = np.where(label == "blocked", (pv_del_att - pv_del_honest) * dt_h, 0.0)   # kWh

    out = pd.DataFrame({
        "Timestamp": df["Timestamp"] if "Timestamp" in df.columns else np.arange(n),
        "Solar_Available_kW": PV, "Total_Demand_kW": Dem, "BESS_Active_Power_kW": BESS,
        "Export_full_kW": np.round(export_full, 4),
        "WMax_honest_pct": np.round(wmax_honest, 2),
        "WMax_attacked_pct": np.round(wmax_att, 2),
        "Command_Label": label,
        "PV_delivered_honest_kW": np.round(pv_del_honest, 4),
        "PV_delivered_attacked_kW": np.round(pv_del_att, 4),
        "Energy_Lost_kWh": np.round(energy_lost, 6),
        "Excess_Export_kWh": np.round(excess_exp, 6),
    })
    outpath = args.clean_csv.replace(".csv", "_level2_command.csv")
    out.to_csv(outpath, index=False)

    # --- report ---
    nf = int((label == "forged").sum()); nb = int((label == "blocked").sum())
    tot_lost = float(energy_lost.sum()); tot_exc = float(excess_exp.sum())
    print(f"\n[i] wrote {outpath}  ({n:,} rows)")
    print(f"[i] command labels: honest={int((label=='honest').sum()):,}  forged={nf:,}  blocked={nb:,}")
    print(f"[i] FORGED attack  -> total energy LOST      = {tot_lost:,.1f} kWh"
          f"   (avg {tot_lost/nf:.3f} kWh/event)" if nf else "[i] FORGED: no eligible rows")
    if nf:
        for s in steps:
            m = (label == "forged") & (np.isclose(wmax_att, s))
            print(f"       forged to {int(s):3d}% : {int(m.sum()):,} events, {float(energy_lost[m].sum()):,.1f} kWh lost")
    print(f"[i] BLOCKED attack -> total EXCESS export     = {tot_exc:,.2f} kWh over the mandated {Ecap:.0f} kW cap"
          f"   (over {nb:,} events)" if nb else "[i] BLOCKED: no legitimate curtailment events to block")

    if args.plot:
        make_plot(out, steps, Ecap, outpath.replace("_level2_command.csv", ""))


def make_plot(out, steps, Ecap, stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 10, "figure.dpi": 140,
                         "axes.grid": True, "grid.linestyle": ":", "grid.alpha": 0.5})
    C_F, C_B, C_OK = "#7a1f2b", "#1f4e79", "#2a9d8f"
    f = out[out.Command_Label == "forged"]; b = out[out.Command_Label == "blocked"]
    fig, ax = plt.subplots(1, 3, figsize=(11.4, 3.5))
    # (a) total damage
    ax[0].bar(["energy lost\n(forged)", "excess export\n(blocked)"],
              [f.Energy_Lost_kWh.sum(), b.Excess_Export_kWh.sum()], color=[C_F, C_B])
    ax[0].set_ylabel("kWh"); ax[0].set_title("(5a) total damage by attack")
    # (b) labels
    vc = out.Command_Label.value_counts()
    ax[1].bar(list(vc.index), list(vc.values), color=[C_OK, C_F, C_B][:len(vc)])
    ax[1].set_title("(5b) command-label counts"); ax[1].set_ylabel("rows")
    # (c) energy lost by forged step
    xs = [f"{int(s)}%" for s in steps]
    ys = [f.loc[np.isclose(f.WMax_attacked_pct, s), "Energy_Lost_kWh"].sum() for s in steps]
    ax[2].bar(xs, ys, color=C_F)
    ax[2].set_title("(5c) energy lost by forged setpoint"); ax[2].set_xlabel("forged WMaxSptPct"); ax[2].set_ylabel("kWh")
    fig.suptitle("Level-2 CCI command attack: needless curtailment (forged) vs blocked curtailment",
                 fontweight="bold", y=1.03)
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(f"{stem}_fig5_level2_command.{e}", bbox_inches="tight", dpi=150 if e == "png" else None)
    plt.close(fig)
    print(f"[i] wrote {stem}_fig5_level2_command.(png/pdf)")


if __name__ == "__main__":
    main()
