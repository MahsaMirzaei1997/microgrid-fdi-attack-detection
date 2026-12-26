"""Phase-5 — ML detector for the physically-consistent FDI attacks that chi-squared cannot see.

Runs on EITHER measurement-attack dataset (one at a time), tagged so results do not overwrite:
  * OFF-MANIFOLD physics-consistent attack  -> a BASELINE (chi-squared blind; easy to detect).
  * REPLAY (manifold-aware, causal) attack   -> the PRIMARY, realistic attack: on-manifold,
    chi-squared-consistent, detectable only by the joint state+exogenous+temporal consistency.

Rigour
------
  * FEATURES: whitelist of exogenous drivers + the electrical ESTIMATES; every leaky column
    (Atk_*/CCI_*/_true/label/flags/Timestamp) excluded.
  * SPLIT: chronological 80/20 (NOT random). Scaler fit on train only.
  * RF: 3-fold TimeSeriesSplit CV + a multi-seed mean+/-sd (M10).
  * Non-learned baselines (M5): a physics innovation rule + a temporal CUSUM.
  * Ablation incl. a plant-INDEPENDENT-driver set (B2: state + weather only, no forgeable
    BESS/demand telemetry).
  * Detection recall stratified by attack strength, all bands shown (M10).

Memory
------
  The full 1.2M-row frame is released right after the arrays are built, the ablation runs on
  column VIEWS of the feature matrix, forests are freed between fits, and the LSTM builds its
  windows per batch. Two safety valves for a RAM-limited machine:
      --subsample K   train on every K-th row (chronological; K=3 roughly thirds the memory)
      --max-depth D   cap the random-forest depth (smaller forests; also curbs over-fitting)

Usage
-----
    python3 train_phase5.py <labeled.csv> [--tag replay] [--seeds 3]
        [--subsample 1] [--max-depth 0] [--window 30] [--epochs 8]

Authors: Ehsan Etesami and Mahsa Mirzaei, University of Genoa.
"""
import sys, argparse, json, os, gc
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, roc_curve)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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


def metrics(y, p, score):
    return {
        "precision": round(precision_score(y, p, zero_division=0), 4),
        "recall": round(recall_score(y, p, zero_division=0), 4),
        "f1": round(f1_score(y, p, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y, score), 4) if len(set(y)) > 1 else float("nan"),
        "confusion": confusion_matrix(y, p).tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=3, help="RF seeds for mean+/-sd (M10)")
    ap.add_argument("--subsample", type=int, default=1, help="train on every K-th row (RAM valve)")
    ap.add_argument("--max-depth", type=int, default=0, help="RF max depth (0 = unlimited)")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--features", default="all",
                    choices=["all", "state_weather", "state"],
                    help="feature tier: all | state_weather (EST + irradiance/temp/solar) | state (EST only)")
    args = ap.parse_args()
    if args.quick:
        args.window = min(args.window, 8); args.epochs = min(args.epochs, 4)
    md = args.max_depth if args.max_depth and args.max_depth > 0 else None
    tag = args.tag or os.path.basename(args.csv).replace(".csv", "")
    def outname(stem, ext): return f"{stem}_{tag}.{ext}"

    def mkrf(n_est, seed=0):
        return RandomForestClassifier(n_estimators=n_est, max_depth=md, class_weight="balanced",
                                      n_jobs=-1, random_state=seed)

    df = pd.read_csv(args.csv)
    if args.subsample > 1:
        df = df.iloc[::args.subsample].reset_index(drop=True)
    feats = feature_list(df.columns)
    # B1: restrict to a threat-model-consistent feature tier
    if args.features != "all":
        WEATHER = ["Irradiance_W_m2", "Temperature_C", "Solar_Available_kW"]
        keep = set(EST) | (set(WEATHER) if args.features == "state_weather" else set())
        feats = [c for c in feats if c in keep]
    present = set(df.columns)
    n = len(df); i_tr = int(n * 0.80)
    print(f"[i] dataset: {args.csv}  (tag='{tag}')")
    print(f"[i] {n:,} rows | {len(feats)} features (tier={args.features}) | subsample={args.subsample} | max_depth={md}")

    X = df[feats].astype(np.float32).values
    y = df[TARGET].astype(int).values
    col_idx = {c: i for i, c in enumerate(feats)}
    # pre-extract everything else needed downstream, then release the big frame
    jcol = df["Chi2_Statistic_J"].astype(np.float64).values if "Chi2_Statistic_J" in present else None
    pv_rep = (df["P_est_MW_Bus1"].astype(np.float64).values * 1000.0) if "P_est_MW_Bus1" in present else None
    pv_exp = df["Solar_Available_kW"].astype(np.float64).values if "Solar_Available_kW" in present else None
    if "Atk_Intensity_pct" in present and df["Atk_Intensity_pct"].abs().sum() > 0:
        strat_col = "Atk_Intensity_pct"
    elif "Atk_MaxVdev_pu" in present:
        strat_col = "Atk_MaxVdev_pu"
    else:
        strat_col = None
    strat_vals = df[strat_col].astype(np.float64).values if strat_col else None
    del df; gc.collect()

    Xtr, Xte = X[:i_tr], X[i_tr:]
    ytr, yte = y[:i_tr], y[i_tr:]
    print(f"[i] split (chronological): train={len(ytr):,}  test={len(yte):,}"
          f"  | train atk={ytr.mean()*100:.1f}%  test atk={yte.mean()*100:.1f}%")
    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)

    results = {}

    # chi-squared baseline (should be useless)
    if jcol is not None:
        jte = jcol[i_tr:]
        results["chi2_baseline"] = metrics(yte, (jte > 23.685).astype(int), jte)

    # non-learned consistency baselines (M5): physics innovation rule + temporal CUSUM,
    # calibrated on clean TRAINING rows only (no classifier learned).
    if pv_rep is not None and pv_exp is not None:
        innov = np.abs(pv_rep - pv_exp)
        clean_tr = innov[:i_tr][ytr == 0]
        thr = float(np.quantile(clean_tr, 0.99))
        results["rule_innovation"] = metrics(yte, (innov[i_tr:] > thr).astype(int), innov[i_tr:])
        mu, sd = float(clean_tr.mean()), float(clean_tr.std() + 1e-9)
        z = (innov - mu) / sd
        S = np.zeros(len(z))
        for t in range(1, len(z)):
            S[t] = max(0.0, S[t - 1] + z[t] - 0.5)
        hthr = float(np.quantile(S[:i_tr][ytr == 0], 0.99))
        results["cusum"] = metrics(yte, (S[i_tr:] > hthr).astype(int), S[i_tr:])

    # 1) Logistic Regression
    lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xtr_s, ytr)
    lr_pred = lr.predict(Xte_s); lr_score = lr.predict_proba(Xte_s)[:, 1]
    results["logreg"] = metrics(yte, lr_pred, lr_score)

    # 2) Random Forest + TimeSeriesSplit CV
    rf = mkrf(200).fit(Xtr, ytr)
    rf_score = rf.predict_proba(Xte)[:, 1]
    rf_pred_te = rf.predict(Xte)
    results["random_forest"] = metrics(yte, rf_pred_te, rf_score)
    importances = sorted(zip(feats, rf.feature_importances_), key=lambda t: -t[1])
    cv_aucs = []
    try:
        for tr_i, va_i in TimeSeriesSplit(n_splits=3).split(Xtr):
            if len(set(ytr[tr_i])) < 2 or len(set(ytr[va_i])) < 2:
                continue
            mdl = mkrf(100).fit(Xtr[tr_i], ytr[tr_i])
            cv_aucs.append(roc_auc_score(ytr[va_i], mdl.predict_proba(Xtr[va_i])[:, 1]))
            del mdl; gc.collect()
    except Exception as e:
        print("[!] CV skipped:", e)
    if cv_aucs:
        results["random_forest"]["cv_auc_mean"] = round(float(np.mean(cv_aucs)), 4)
        results["random_forest"]["cv_auc_std"] = round(float(np.std(cv_aucs)), 4)
    del rf; gc.collect()

    # multi-seed RF robustness (M10): mean +/- sd over several seeds (one forest at a time)
    if args.seeds and args.seeds > 1:
        s_auc, s_f1 = [], []
        for sdd in range(args.seeds):
            rs = mkrf(200, seed=sdd).fit(Xtr, ytr)
            sc = rs.predict_proba(Xte)[:, 1]
            s_auc.append(roc_auc_score(yte, sc) if len(set(yte)) > 1 else float("nan"))
            s_f1.append(f1_score(yte, (sc > 0.5).astype(int), zero_division=0))
            del rs, sc; gc.collect()
        results["random_forest"]["seed_auc_mean"] = round(float(np.nanmean(s_auc)), 4)
        results["random_forest"]["seed_auc_std"] = round(float(np.nanstd(s_auc)), 4)
        results["random_forest"]["seed_f1_mean"] = round(float(np.mean(s_f1)), 4)
        results["random_forest"]["seed_f1_std"] = round(float(np.std(s_f1)), 4)
        print(f"[i] RF over {args.seeds} seeds: AUC {np.nanmean(s_auc):.4f} +/- {np.nanstd(s_auc):.4f}  "
              f"F1 {np.mean(s_f1):.4f} +/- {np.std(s_f1):.4f}")

    # 3) LSTM (temporal) — windows built PER BATCH (low memory). Skipped if torch is absent.
    lstm_score = None; lstm_yte = None
    try:
        import torch
        from torch import nn
        torch.manual_seed(0)
        w = args.window
        if len(Xtr_s) > w and len(Xte_s) > w:
            Xtr32 = Xtr_s.astype(np.float32); Xte32 = Xte_s.astype(np.float32)
            tr_end = np.arange(w - 1, len(Xtr32)); te_end = np.arange(w - 1, len(Xte32))
            ytr_w = ytr[w - 1:].astype(np.float32); yte_w = yte[w - 1:].astype(np.float32)

            def batch_windows(Xs, ends):
                return np.stack([Xs[e - w + 1:e + 1] for e in ends]).astype(np.float32)

            class LSTMNet(nn.Module):
                def __init__(self, d):
                    super().__init__()
                    self.lstm = nn.LSTM(d, 64, num_layers=2, batch_first=True, dropout=0.2)
                    self.fc = nn.Linear(64, 1)
                def forward(self, x):
                    o, _ = self.lstm(x); return self.fc(o[:, -1, :]).squeeze(-1)
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            net = LSTMNet(Xtr32.shape[1]).to(dev)
            pos_w = torch.tensor([(ytr_w == 0).sum() / max((ytr_w == 1).sum(), 1)], dtype=torch.float32, device=dev)
            opt = torch.optim.Adam(net.parameters(), lr=1e-3)
            lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
            yt = torch.tensor(ytr_w, device=dev); bs = 2048
            for ep in range(args.epochs):
                net.train(); perm = np.random.permutation(len(tr_end)); last = 0.0
                for i in range(0, len(perm), bs):
                    sel = perm[i:i + bs]
                    xb = torch.tensor(batch_windows(Xtr32, tr_end[sel]), device=dev)
                    yb = yt[torch.tensor(sel, device=dev)]
                    opt.zero_grad(); loss = lossf(net(xb), yb); loss.backward(); opt.step()
                    last = float(loss.item())
                print(f"    LSTM epoch {ep+1}/{args.epochs}  loss={last:.4f}", flush=True)
            net.eval(); parts = []
            with torch.no_grad():
                for i in range(0, len(te_end), bs):
                    xb = torch.tensor(batch_windows(Xte32, te_end[i:i + bs]), device=dev)
                    parts.append(torch.sigmoid(net(xb)).cpu().numpy())
            sc = np.concatenate(parts)
            lstm_score, lstm_yte = sc, yte_w
            results["lstm"] = metrics(yte_w, (sc > 0.5).astype(int), sc)
    except ImportError:
        print("[!] torch not installed; skipping LSTM. (pip install torch)")

    # report
    print("\n==================== RESULTS (test set, tag='%s') ====================" % tag)
    print(f"{'model':16s} {'precision':>9s} {'recall':>8s} {'F1':>7s} {'ROC-AUC':>8s}")
    for k, m in results.items():
        print(f"{k:16s} {m['precision']:>9.3f} {m['recall']:>8.3f} {m['f1']:>7.3f} {m['roc_auc']:>8.3f}")
    if cv_aucs:
        print(f"[i] RF TimeSeriesSplit CV AUC = {np.mean(cv_aucs):.4f} +/- {np.std(cv_aucs):.4f} (n={len(cv_aucs)} folds)")
    print("\n[i] top-10 RF feature importances:")
    for name, imp in importances[:10]:
        print(f"      {name:28s} {imp:.4f}")

    # ablation on column VIEWS of X (B2 = state + independent weather, no forgeable telemetry)
    print("\n[i] ablation — RF on reduced feature sets (test F1 / ROC-AUC):")
    indep = [c for c in ("Irradiance_W_m2", "Temperature_C", "Solar_Available_kW") if c in col_idx]
    exog_now = [c for c in EXOG if c in col_idx]; est_now = [c for c in EST if c in col_idx]
    abl = {}
    for name, cols in [("weather only", [c for c in ("Irradiance_W_m2", "Temperature_C") if c in col_idx]),
                       ("all exogenous", exog_now), ("state estimates only", est_now),
                       ("state + indep weather", est_now + indep), ("ALL features", feats)]:
        if not cols:
            continue
        idx = [col_idx[c] for c in cols]
        r = mkrf(120).fit(X[:i_tr][:, idx], y[:i_tr])
        sc = r.predict_proba(X[i_tr:][:, idx])[:, 1]
        f1 = f1_score(yte, (sc > 0.5).astype(int), zero_division=0)
        auc = roc_auc_score(yte, sc) if len(set(yte)) > 1 else float("nan")
        abl[name] = {"f1": round(f1, 4), "auc": round(auc, 4)}
        print(f"      {name:22s} F1={f1:.3f}  AUC={auc:.3f}")
        del r, sc; gc.collect()

    # detection recall vs attack strength (all bands shown)
    strat = {}
    if strat_col:
        sv = strat_vals[i_tr:]
        preds = {"logreg": lr_pred, "random_forest": rf_pred_te}
        if strat_col == "Atk_Intensity_pct":
            bins = [(0, 1), (1, 3), (3, 6), (6, 10), (10, 100)]; unit = "%"
        else:
            bins = [(0, 0.002), (0.002, 0.005), (0.005, 0.01), (0.01, 0.02), (0.02, 1e9)]; unit = "pu"
        print(f"\n[i] detection recall vs attack strength ({strat_col}, test attacked rows):")
        print(f"      {'strength('+unit+')':>16s} {'n':>7s} " + " ".join(f"{m:>14s}" for m in preds))
        for lo, hi in bins:
            mask = (yte == 1) & (sv >= lo) & (sv < hi)
            nrow = int(mask.sum())
            if nrow == 0:
                continue
            row = {m: round(float(preds[m][mask].mean()), 3) for m in preds}
            strat[f"{lo}-{hi}{unit}"] = {"n": nrow, **row}
            print(f"      {f'{lo}-{hi}':>16s} {nrow:>7d} " + " ".join(f"{row[m]:>14.3f}" for m in preds))

    json.dump({"tag": tag, "subsample": args.subsample, "max_depth": md,
               "results": results, "rf_importances": importances, "features": feats,
               "ablation": abl, "recall_by_strength": strat},
              open(outname("phase5_results", "json"), "w"), indent=1)
    print(f"\n[i] wrote {outname('phase5_results','json')}")

    # figures
    fig, ax = plt.subplots(figsize=(5.6, 5))
    curves = [("Logistic Reg.", lr_score, yte), ("Random Forest", rf_score, yte)]
    if lstm_score is not None:
        curves.append(("LSTM", lstm_score, lstm_yte))
    for name, sc, yy in curves:
        fpr, tpr, _ = roc_curve(yy, sc); ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC={roc_auc_score(yy, sc):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
    ax.set_title(f"Phase-5 detectors: ROC [{tag}]")
    ax.legend(frameon=False, fontsize=9); fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(outname("phase5_roc", e), dpi=150, bbox_inches="tight")
    plt.close(fig)

    top = importances[:12][::-1]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.barh([t[0] for t in top], [t[1] for t in top], color="#1f4e79")
    ax.set_title(f"Random-Forest feature importance (top 12) [{tag}]"); ax.set_xlabel("importance")
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(outname("phase5_feature_importance", e), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[i] wrote {outname('phase5_roc','png')}, {outname('phase5_feature_importance','png')}")


if __name__ == "__main__":
    main()
