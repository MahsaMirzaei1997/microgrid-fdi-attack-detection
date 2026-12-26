"""add_cci_labels.py (v2, EXPORT-BASED) — attach CCI operational-consequence labels to the
poisoned dataset, under the SINGLE shared zero-export curtailment law (cci_model.py).

What changed vs v1
------------------
v1 derived the consequence from the SIGN of the estimated-voltage shift (an over-voltage
curtailment assumption). That made Level 1 use a DIFFERENT curtailment trigger from Level 2
(which uses export), so the two attack levels modelled two inconsistent CCIs, and it counted
EVERY attacked row as needless/blocked even when the curtailment decision did not actually
change.

v2 unifies everything on the Level-2 zero-export law. For each row it compares the DSO/CCI's
curtailment decision computed from the TRUE grid exchange vs from the ATTACKED (forged) grid
exchange, both read as net export at the PCC:

      E_true     = -P_est_Bus0(clean)    * 1000   (kW)
      E_apparent = -P_est_Bus0(poisoned) * 1000   (kW)   # what the attacked CCI believes

Running cci_model.curtail() on each gives the PV the plant SHOULD deliver vs what it ACTUALLY
delivers (obeying the command the CCI issues from the forged export). The difference is the
operational consequence, in kWh, in the SAME currency as Level 2:

      PV_deliv_true < -- honest       PV_deliv_app < -- what the plant does under attack
      needless_curtailment : app delivers LESS than honest  -> energy LOST   (fake export)
      blocked_curtailment  : app delivers MORE than honest  -> excess export (hidden export)
      none                 : the forged export did not change the curtailment decision

Clean rows have E_apparent == E_true, so they are automatically 'none' with zero energy — the
label isolates the ATTACK's effect, nothing else.

New / overwritten columns
    CCI_Export_true_kW, CCI_Export_apparent_kW,
    CCI_WMax_true_pct, CCI_WMax_apparent_pct,
    Atk_Energy_Lost_kWh, Atk_Excess_Export_kWh,
    Atk_Operational_Effect        (overwritten with the export-based label)

Memory-safe (chunked): reads only the clean P_est_Bus0 column up front, then streams the
poisoned file in row chunks. Peak memory ~ one chunk.

Usage
-----
    python3 add_cci_labels.py <clean.csv> <poisoned.csv> [out.csv] [--chunk 200000] [--export-cap 0.0]
    # default out = <poisoned>_cci.csv ; pass the poisoned name as out.csv to overwrite in place

Authors: Ehsan Etesami and Mahsa Mirzaei, University of Genoa.
"""
import sys, os
import numpy as np
import pandas as pd
import cci_model


def _has_col(path, name):
    with open(path, "r") as f:
        return name in f.readline().strip().split(",")


def detect_dt_hours(ts):
    try:
        t = pd.to_datetime(ts); d = t.diff().dropna().dt.total_seconds().median()
        if d and d > 0:
            return float(d) / 3600.0
    except Exception:
        pass
    return None


def main():
    args = list(sys.argv[1:])
    chunk, ecap = 200000, 0.0
    if "--chunk" in args:
        i = args.index("--chunk"); chunk = int(args[i + 1]); del args[i:i + 2]
    if "--export-cap" in args:
        i = args.index("--export-cap"); ecap = float(args[i + 1]); del args[i:i + 2]
    if len(args) < 2:
        print("usage: python3 add_cci_labels.py <clean.csv> <poisoned.csv> [out.csv] "
              "[--chunk N] [--export-cap 0.0]"); sys.exit(1)
    clean_path, pois_path = args[0], args[1]
    out_path = args[2] if len(args) > 2 else pois_path.replace(".csv", "_cci.csv")
    overwrite = os.path.abspath(out_path) == os.path.abspath(pois_path)
    tmp_path = out_path + ".tmp" if overwrite else out_path
    EPS = 1e-6

    # 1) clean PCC estimate (and Timestamp for dt / alignment) — small
    use = ["P_est_MW_Bus0"] + (["Timestamp"] if _has_col(clean_path, "Timestamp") else [])
    clean = pd.read_csv(clean_path, usecols=use)
    p0_clean = clean["P_est_MW_Bus0"].to_numpy()
    ts_clean = clean["Timestamp"].to_numpy() if "Timestamp" in clean.columns else None
    n_clean = len(clean)
    dt_h = detect_dt_hours(clean["Timestamp"]) if "Timestamp" in clean.columns else None
    if dt_h is None:
        dt_h = 1.0 / 3600.0
    del clean

    # 2) stream poisoned, label, append
    first, off = True, 0
    counts = {"none": 0, "needless_curtailment": 0, "blocked_curtailment": 0}
    tot_lost = tot_exc = 0.0
    for ch in pd.read_csv(pois_path, chunksize=chunk):
        m = len(ch); gidx = np.arange(off, off + m)
        if off + m > n_clean:
            sys.exit(f"[!] poisoned has more rows than clean ({off+m} > {n_clean}); files do not match.")
        if ts_clean is not None and "Timestamp" in ch.columns:
            if not (ch["Timestamp"].to_numpy() == ts_clean[gidx]).all():
                sys.exit(f"[!] row ORDER mismatch at rows {off}..{off+m}; cannot align.")

        pv = ch["Solar_Available_kW"].to_numpy(float)
        E_true = cci_model.export_from_pcc(p0_clean[gidx])
        E_app = cci_model.export_from_pcc(ch["P_est_MW_Bus0"].to_numpy(float))
        wmax_true, pvd_true = cci_model.curtail(E_true, pv, ecap)
        wmax_app, pvd_app = cci_model.curtail(E_app, pv, ecap)

        atk = ch["Attack_Label"].to_numpy() == 1
        d = pvd_true - pvd_app                        # >0 : plant delivers less than it should
        lost = np.where(atk & (d > EPS), d * dt_h, 0.0)          # needless curtailment energy
        exc = np.where(atk & (d < -EPS), (-d) * dt_h, 0.0)       # blocked -> excess export
        eff = np.full(m, "none", dtype=object)
        eff[atk & (d > EPS)] = "needless_curtailment"
        eff[atk & (d < -EPS)] = "blocked_curtailment"

        ch["CCI_Export_true_kW"] = np.round(E_true, 4)
        ch["CCI_Export_apparent_kW"] = np.round(E_app, 4)
        ch["CCI_WMax_true_pct"] = np.round(wmax_true, 2)
        ch["CCI_WMax_apparent_pct"] = np.round(wmax_app, 2)
        ch["Atk_Energy_Lost_kWh"] = np.round(lost, 6)
        ch["Atk_Excess_Export_kWh"] = np.round(exc, 6)
        ch["Atk_Operational_Effect"] = eff

        for k in counts:
            counts[k] += int((eff == k).sum())
        tot_lost += float(lost.sum()); tot_exc += float(exc.sum())
        ch.to_csv(tmp_path, index=False, mode="w" if first else "a", header=first)
        first = False; off += m
        print(f"  ...labeled {off:,} rows", end="\r", flush=True)

    if overwrite:
        os.replace(tmp_path, out_path)
    atk_tot = counts["needless_curtailment"] + counts["blocked_curtailment"]
    print(f"\n[i] wrote {out_path}  ({off:,} rows)  | export-cap={ecap:.1f} kW, dt={dt_h*3600:.0f}s")
    print(f"[i] attack consequence (zero-export law):")
    print(f"      needless_curtailment : {counts['needless_curtailment']:,}")
    print(f"      blocked_curtailment  : {counts['blocked_curtailment']:,}")
    print(f"      no decision flip     : (attacked rows labelled 'none')")
    print(f"[i] energy: needless-curtailment LOST = {tot_lost:,.1f} kWh | "
          f"blocked excess export = {tot_exc:,.1f} kWh")


if __name__ == "__main__":
    main()
