"""train_and_save_model.py — train + save the LIVE bus-voltage detector for the real-time demo.

The live bridge exposes the four bus three-phase voltage magnitudes (a live-deployable SUBSET of
the Phase-5 feature set). The live attack drops bus voltages, so we detect on the per-bus RATIO
of each bus voltage to its clean baseline — which is scale-invariant and operating-point-robust.

Training features = V_est_poisoned_Bus_b / V_est_clean_Bus_b  (b=0..3):
  * clean rows  -> ratio == 1 (not attacked), + realistic measurement noise added so the model
    learns a tolerance band instead of the unrealistic exact-1.0;
  * attacked rows -> the forged ratio.
Label = Attack_Label. A Random Forest is trained and saved (joblib) with its metadata, to be
loaded by live_detector.py.

Usage
-----
    python3 train_and_save_model.py <clean.csv> <poisoned_cci.csv> [--sample 300000]
        [--noise 0.0006] [--out live_model.joblib]

Authors: Ehsan Etesami and Mahsa Mirzaei, University of Genoa.
"""
import sys, argparse
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

VB = [f"V_est_pu_Bus{b}" for b in range(4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clean_csv")
    ap.add_argument("poisoned_csv")
    ap.add_argument("--sample", type=int, default=300000, help="rows to train on (0 = all)")
    ap.add_argument("--noise", type=float, default=0.0006, help="ratio measurement-noise std added in training")
    ap.add_argument("--out", default="live_model.joblib")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    clean = pd.read_csv(args.clean_csv, usecols=VB).to_numpy(float)
    pois = pd.read_csv(args.poisoned_csv, usecols=VB + ["Attack_Label"])
    y = pois["Attack_Label"].to_numpy(int)
    pois_v = pois[VB].to_numpy(float)
    if len(clean) != len(pois_v):
        sys.exit(f"[!] row count mismatch: clean {len(clean)} vs poisoned {len(pois_v)}")

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(clean != 0, pois_v / clean, 1.0)      # clean rows -> 1.0 exactly
    n = len(ratio)
    rng = np.random.default_rng(args.seed)

    idx = np.arange(n)
    if args.sample and n > args.sample:
        idx = rng.choice(n, args.sample, replace=False)
    Xr = ratio[idx].copy()
    yr = y[idx]
    # add realistic measurement noise so clean ratios form a BAND, not an exact 1.0
    Xr = Xr + rng.normal(0.0, args.noise, Xr.shape)

    # chronological-ish holdout for a quick quality read (not the headline)
    cut = int(len(Xr) * 0.8)
    rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=0)
    rf.fit(Xr[:cut], yr[:cut])
    pred = rf.predict(Xr[cut:]); score = rf.predict_proba(Xr[cut:])[:, 1]
    yte = yr[cut:]
    print(f"[i] trained on {len(Xr):,} rows (attack rate {yr.mean()*100:.1f}%), noise std {args.noise}")
    if len(set(yte)) > 1:
        print(f"[i] holdout: precision={precision_score(yte,pred):.3f} recall={recall_score(yte,pred):.3f} "
              f"F1={f1_score(yte,pred):.3f} AUC={roc_auc_score(yte,score):.3f}")
    print(f"[i] feature importances (per bus ratio): "
          f"{dict(zip(VB, np.round(rf.feature_importances_,3)))}")

    joblib.dump({"model": rf, "buses": VB, "feature": "tp_mag / clean_baseline per bus",
                 "noise_std": args.noise, "svid_order": ["MU0_Grid", "MU1_PV", "MU2_BESS", "MU3_Load"]},
                args.out)
    print(f"[i] saved -> {args.out}")


if __name__ == "__main__":
    main()
