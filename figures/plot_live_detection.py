"""plot_live_detection.py — turn a live_detector.py --log CSV into the paper figure + metrics.

Reads live_detection_log.csv (columns: t_s, dev_pv_pct, dev_bess_pct, dev_load_pct, p_attack,
alarm) and produces, fully from the log (reproducible):

  * a two-panel timeline figure (per-bus voltage deviation; detector p_attack with the true
    attack window shaded),
  * and the key operating metrics: false-alarm rate on clean traffic, detection recall during
    the attack, detection latency, and recovery latency.

Ground truth for the attack window is taken from the PHYSICAL forgery itself: the attack drops
bus voltages by >1%, while clean traffic stays within ~0.2% of the baseline, so a row is "under
attack" iff any bus deviation exceeds --atk-threshold (default 1.0%). This is unambiguous here
(clean |dev| < 0.2%, attacked |dev| up to 100%).

Usage
-----
    python3 plot_live_detection.py live_detection_log.csv [--atk-threshold 1.0]

Authors: Ehsan Etesami and Mahsa Mirzaei, University of Genoa.
"""
import sys, argparse, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--atk-threshold", type=float, default=1.0, help="|dev|%% above which a row is truly under attack")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    t = df["t_s"].values
    dev = df[["dev_pv_pct", "dev_bess_pct", "dev_load_pct"]].values
    p = df["p_attack"].values
    alarm = df["alarm"].values.astype(int)

    # ground-truth attack window from the physical forgery magnitude
    true_atk = (np.abs(dev).max(axis=1) > args.atk_threshold).astype(int)
    n = len(df)
    n_atk = int(true_atk.sum()); n_clean = n - n_atk

    # metrics
    fp = int(((alarm == 1) & (true_atk == 0)).sum())
    fn = int(((alarm == 0) & (true_atk == 1)).sum())
    fp_rate = fp / n_clean * 100 if n_clean else 0.0
    recall = (n_atk - fn) / n_atk * 100 if n_atk else float("nan")

    # detection latency: first alarm at/after the attack starts, minus attack start
    det_lat = rec_lat = None
    if n_atk:
        atk_start = t[np.argmax(true_atk == 1)]
        after = (t >= atk_start) & (alarm == 1)
        if after.any():
            det_lat = float(t[np.argmax(after)] - atk_start)
        atk_end = t[len(true_atk) - 1 - np.argmax(true_atk[::-1] == 1)]
        rec = (t > atk_end) & (alarm == 0)
        if rec.any():
            rec_lat = float(t[np.argmax(rec)] - atk_end)

    print("==== LIVE DETECTION — operating metrics (from the log) ====")
    print(f"  decisions: {n}  | clean {n_clean}  | under attack {n_atk}")
    print(f"  false alarms on clean traffic : {fp}  -> false-alarm rate = {fp_rate:.2f}%")
    print(f"  missed detections during attack: {fn}  -> detection recall = {recall:.2f}%")
    if det_lat is not None:
        print(f"  detection latency (attack onset -> first alarm): {det_lat:.2f} s")
    if rec_lat is not None:
        print(f"  recovery latency  (attack stop  -> back to clean): {rec_lat:.2f} s")

    json.dump({"decisions": n, "clean": n_clean, "attacked": n_atk,
               "false_alarms": fp, "false_alarm_rate_pct": round(fp_rate, 3),
               "missed": fn, "recall_pct": round(float(recall), 3),
               "detection_latency_s": det_lat, "recovery_latency_s": rec_lat,
               "atk_threshold_pct": args.atk_threshold}, open("live_detection_metrics.json", "w"), indent=1)

    # figure
    fig, ax = plt.subplots(2, 1, figsize=(9.5, 5.4), sharex=True,
                           gridspec_kw={"height_ratios": [2, 1]})
    # shade the true attack window(s)
    edges = np.diff(np.concatenate([[0], true_atk, [0]]))
    for s, e in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
        for a in ax:
            a.axvspan(t[s], t[min(e, n-1)], color="#f3d9dc", label="_nolegend_")
    ax[0].plot(t, dev[:, 0], lw=1.1, label="PV (Bus1)", color="#1f4e79")
    ax[0].plot(t, dev[:, 1], lw=1.1, label="BESS (Bus2)", color="#2a9d8f")
    ax[0].plot(t, dev[:, 2], lw=1.1, label="Load (Bus3)", color="#7a1f2b")
    ax[0].set_ylabel("bus-voltage deviation\nfrom clean baseline (%)")
    ax[0].legend(frameon=False, fontsize=8, ncol=3, loc="lower left")
    ax[0].set_title("Live real-time detection on the IEC 61850 bridge "
                    f"(false-alarm {fp_rate:.2f}%, recall {recall:.1f}%, "
                    f"latency {det_lat:.1f}s)" if det_lat is not None else "Live real-time detection")
    ax[0].grid(True, ls=":", alpha=0.5)
    ax[1].plot(t, p, lw=1.3, color="#c1121f")
    ax[1].axhline(0.5, ls="--", lw=0.9, color="k", alpha=0.6)
    ax[1].set_ylabel("detector\np(attack)"); ax[1].set_xlabel("time (s)")
    ax[1].set_ylim(-0.05, 1.05); ax[1].grid(True, ls=":", alpha=0.5)
    ax[1].text(0.01, 0.1, "shaded = attack active", transform=ax[1].transAxes, fontsize=8, color="#7a1f2b")
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(f"fig_live_detection.{e}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("\n[i] wrote fig_live_detection.(png/pdf) and live_detection_metrics.json")


if __name__ == "__main__":
    main()
