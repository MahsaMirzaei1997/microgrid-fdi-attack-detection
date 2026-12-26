"""phase5_damage.py — tie the Level-1 MEASUREMENT detector to the OPERATIONAL DAMAGE it prevents.

Closes the loop for the measurement path, exactly as phase5_applied.py does for the command
path. The dataset must already carry the CCI energy labels from add_cci_labels.py (v2), i.e. the
columns Atk_Energy_Lost_kWh / Atk_Excess_Export_kWh produced under the shared zero-export law.

Logic: a behavioural IDS at the DSO/CCI monitoring layer flags the physics-consistent FDI before
the operator acts on the forged measurement, so the needless-curtailment energy that the forged
measurement would have caused is PREVENTED on every caught attacked row. We quantify, on the
held-out test window, the energy with vs without the IDS — turning "a classifier" into "protects
the curtailment decision, saving X kWh".

Same detector pipeline as train_phase5.py: whitelist features (no leakage), chronological 80/20
split, scaler fit on train only. Random Forest is the reported detector (the interpretable one);
on the replay dataset the LSTM catches more, so its prevented-energy is an UPPER bound on this.

Usage
-----
    python3 phase5_damage.py <..._cci.csv> [--tag off_manifold|replay]

Authors: Ehsan Etesami and Mahsa Mirzaei, University of Genoa.
"""
import sys, argparse, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

TARGET = "Attack_Label"
EXOG = ["Irradiance_W_m2", "Temperature_C", "Solar_Available_kW", "Critical_Load_kW",
        "Non_Critical_Load_kW", "Total_Demand_kW", "Reactive_Demand_kVAR",
        "BESS_Active_Power_kW", "BESS_Reactive_Power_kVAR", "BESS_SoC_percent"]
EST = ([f"V_est_pu_Bus{b}" for b in range(4)] + [f"Theta_est_deg_Bus{b}" for b in range(4)] +
       [f"P_est_MW_Bus{b}" for b in range(4)] + [f"Q_est_MVAR_Bus{b}" for b in range(4)] +
       [f"P_from_est_MW_Line{l}" for l in range(3)] + [f"Q_from_est_MVAR_Line{l}" for l in range(3)])
EXTRA = ["Chi2_Statistic_J"]


def feature_list(cols):
    feats = [c for c in (EXOG + EST + EXTRA) if c in cols]
    banned = ("Atk_", "CCI_", "_true", "I_true")
    return [c for c in feats if not any(b in c for b in banned) and c != TARGET]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    tag = args.tag or os.path.basename(args.csv).replace(".csv", "")

    df = pd.read_csv(args.csv)
    for c in ("Atk_Energy_Lost_kWh", "Atk_Excess_Export_kWh"):
        if c not in df.columns:
            sys.exit(f"[!] {c} missing — run add_cci_labels.py (v2) on this dataset first.")
    feats = feature_list(df.columns)
    X = df[feats].astype(float).values
    y = df[TARGET].astype(int).values
    n = len(df); i_tr = int(n * 0.80)
    print(f"[i] {n:,} rows (tag='{tag}') | {len(feats)} features | split 80/20")

    rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=0)
    rf.fit(X[:i_tr], y[:i_tr])
    pred = rf.predict(X[i_tr:]); score = rf.predict_proba(X[i_tr:])[:, 1]
    yte = y[i_tr:]
    print(f"[i] RF detection (test): precision={precision_score(yte,pred,zero_division=0):.3f} "
          f"recall={recall_score(yte,pred,zero_division=0):.3f} "
          f"F1={f1_score(yte,pred,zero_division=0):.3f} "
          f"AUC={roc_auc_score(yte,score):.3f}")

    te = df.iloc[i_tr:].reset_index(drop=True)
    lost = te["Atk_Energy_Lost_kWh"].values
    exc = te["Atk_Excess_Export_kWh"].values
    caught = pred == 1
    tot_lost, tot_exc = lost.sum(), exc.sum()
    prev_lost, prev_exc = lost[caught].sum(), exc[caught].sum()

    print("\n[i] OPERATIONAL DAMAGE PREVENTED on the test window "
          "(measurement IDS protects the zero-export curtailment decision):")
    print(f"      needless-curtailment energy : without IDS = {tot_lost:8.1f} kWh | "
          f"prevented = {prev_lost:8.1f} kWh ({(prev_lost/tot_lost*100 if tot_lost else 0):.1f}%)")
    print(f"      blocked excess-export energy: without IDS = {tot_exc:8.2f} kWh | "
          f"prevented = {prev_exc:8.2f} kWh ({(prev_exc/tot_exc*100 if tot_exc else 0):.1f}%)")

    out = {"tag": tag,
           "detection": {"precision": round(float(precision_score(yte, pred, zero_division=0)), 4),
                         "recall": round(float(recall_score(yte, pred, zero_division=0)), 4),
                         "f1": round(float(f1_score(yte, pred, zero_division=0)), 4),
                         "auc": round(float(roc_auc_score(yte, score)), 4)},
           "damage_kwh": {"needless_without_ids": round(float(tot_lost), 2),
                          "needless_prevented": round(float(prev_lost), 2),
                          "blocked_without_ids": round(float(tot_exc), 2),
                          "blocked_prevented": round(float(prev_exc), 2)}}
    json.dump(out, open(f"phase5_damage_{tag}.json", "w"), indent=1)

    fig, ax = plt.subplots(figsize=(5.6, 4))
    without = [tot_lost, tot_exc]; residual = [tot_lost - prev_lost, tot_exc - prev_exc]
    x = np.arange(2)
    ax.bar(x, without, width=0.5, color="#c0c0c0", label="without IDS (attack impact)")
    ax.bar(x, residual, width=0.5, color="#7a1f2b", label="remaining with IDS")
    ax.set_xticks(x); ax.set_xticklabels(["needless curtailment\n(forged measurements)", "blocked\nexcess export"])
    ax.set_ylabel("energy (kWh)")
    ax.set_title(f"Level-1 measurement IDS: curtailment damage prevented [{tag}]")
    ax.legend(frameon=False, fontsize=9); fig.tight_layout()
    for e in ("png", "pdf"): fig.savefig(f"phase5_damage_{tag}.{e}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[i] wrote phase5_damage_{tag}.json and phase5_damage_{tag}.(png/pdf)")


if __name__ == "__main__":
    main()
