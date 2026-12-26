"""live_detector.py — REAL-TIME behavioural IDS on the live IEC 61850 shared-memory bridge.

Deploys the Phase-5 detection principle live: it reads the four bus three-phase voltage
magnitudes straight off the bridge and, every ~0.2 s, asks the trained model (live_model.joblib,
from train_and_save_model.py) whether the current state is an attack. It is self-calibrating:
at startup it measures a CLEAN per-bus baseline, then classifies on the per-bus ratio
tp_mag / baseline (scale-invariant, operating-point-robust).

This is the live counterpart of the offline study: the same behavioural monitor, now catching a
real attack as it happens on real IEC 61850 traffic (a deployability demonstration). It monitors
the measurement/uplink path (bus voltages), consistent with the Level-1 study.

Run (bridge created by the root subscriber, so run as root with the venv python):
    sudo $(which python3) live_detector.py [--model live_model.joblib] [--calib 3.0] [--hz 5]

Start it on the CLEAN system (publisher+subscriber up, no attack yet) so the baseline is clean;
then launch live_attack_monitor.py in another terminal and watch it flip to ALARM.

Authors: Ehsan Etesami and Mahsa Mirzaei, University of Genoa.
"""
import sys, time, math, argparse
import numpy as np
import joblib
from shm_reader import GridSHM, SVID


def tp_mag(mu):
    return math.sqrt((mu["v_a"] ** 2 + mu["v_b"] ** 2 + mu["v_c"] ** 2) / 1.5)


def read_mags(g):
    snap = g.snapshot()
    return np.array([tp_mag(GridSHM.mu_from_snap(snap, b)) for b in range(4)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="live_model.joblib")
    ap.add_argument("--calib", type=float, default=3.0, help="clean baseline window (s)")
    ap.add_argument("--hz", type=float, default=5.0, help="decisions per second")
    ap.add_argument("--win", type=float, default=0.2, help="averaging window per decision (s)")
    ap.add_argument("--log", default=None, help="CSV file to log every decision (for the paper figure)")
    args = ap.parse_args()

    bundle = joblib.load(args.model)
    model = bundle["model"]
    print(f"[i] loaded model ({args.model}); feature = {bundle.get('feature')}")

    logf = None
    if args.log:
        logf = open(args.log, "w")
        logf.write("t_s,dev_pv_pct,dev_bess_pct,dev_load_pct,p_attack,alarm\n")
        print(f"[i] logging decisions to {args.log}")

    g = GridSHM()
    # --- clean baseline ---
    print(f"[i] calibrating CLEAN baseline for {args.calib:.0f}s — DO NOT start the attack yet...")
    base = []
    t0 = time.time()
    while time.time() - t0 < args.calib:
        base.append(read_mags(g)); time.sleep(0.02)
    baseline = np.median(np.array(base), axis=0)
    print("[i] baseline tp_mag per bus: " + "  ".join(f"{SVID[b]}={baseline[b]:.2f}" for b in range(4)))
    print("\n[i] LIVE DETECTION — launch live_attack_monitor.py in another terminal now.\n")
    print(f" {'t(s)':>6} {'PV%':>7} {'BESS%':>7} {'Load%':>7} {'p_attack':>9}  verdict")

    period = 1.0 / args.hz
    t_start = time.time()
    try:
        while True:
            # average tp_mag over a short window to suppress per-sample noise
            w = []
            tw = time.time()
            while time.time() - tw < args.win:
                w.append(read_mags(g)); time.sleep(0.005)
            mags = np.mean(np.array(w), axis=0)
            ratio = mags / baseline                      # per-bus ratio vs clean baseline
            p = float(model.predict_proba(ratio.reshape(1, -1))[0, 1])
            verdict = "  *** ALARM ***" if p >= 0.5 else "ok"
            dev = (ratio - 1.0) * 100.0                  # per-bus % deviation (bus1..3 = PV/BESS/Load)
            t = time.time() - t_start
            print(f" {t:6.1f} {dev[1]:7.2f} {dev[2]:7.2f} {dev[3]:7.2f} {p:9.3f}  {verdict}")
            if logf:
                logf.write(f"{t:.2f},{dev[1]:.3f},{dev[2]:.3f},{dev[3]:.3f},{p:.4f},{int(p>=0.5)}\n")
                logf.flush()
            time.sleep(max(0.0, period - args.win))
    except KeyboardInterrupt:
        print("\n[i] stopped.")
    if logf:
        logf.close()
    g.close()


if __name__ == "__main__":
    main()
