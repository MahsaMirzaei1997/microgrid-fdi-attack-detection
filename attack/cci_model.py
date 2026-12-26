"""cci_model.py — the SINGLE, shared CCI/DSO curtailment control law (zero-export PF2).

This one function is used by BOTH the Level-1 operational-consequence labeller
(add_cci_labels.py) and the Level-2 command-attack models, so the whole use-case rests on
ONE curtailment law instead of two inconsistent ones.

Law (reverse-power / zero-export active-power limitation = PF2):
  The DSO/CCI limits the plant's active power so the net export to the grid does not exceed
  E_cap (default 0 kW = zero-export, a real dispatch limit for small DER). Given the net
  export E (kW, >0 = exporting to the grid) and the available PV (kW), it issues an
  active-power setpoint WMax (% of available PV) that caps the export at E_cap:

        E <= E_cap :  WMax = 100%                              (no curtailment)
        E >  E_cap :  curtail PV by (E - E_cap)
                      WMax = 100 * max(0, PV - (E - E_cap)) / PV

  PV delivered = WMax/100 * PV. Curtailment can only remove PV that exists (WMax in [0,100]).

Export convention: E = net reverse power at the PCC. Physically E = -P_est_Bus0 (the grid-
exchange estimate). Both the Level-1 labeller and the Level-2 command models read E from this
same PCC estimate, so the whole use-case rests on one export quantity and one curtailment law.
(An earlier Level-2 variant approximated E by the lossless balance PV + BESS - Demand; that
proxy is driven by the per-step dispatch fluctuation rather than true reverse power and is no
longer used.)

Authors: Ehsan Etesami and Mahsa Mirzaei, University of Genoa.
"""
import numpy as np


def curtail(export_kw, pv_kw, e_cap=0.0):
    """Zero-export PF2 curtailment. Returns (WMax_pct, PV_delivered_kW), elementwise."""
    export_kw = np.asarray(export_kw, dtype=float)
    pv_kw = np.asarray(pv_kw, dtype=float)
    over = np.maximum(0.0, export_kw - e_cap)                 # export above the cap
    pv_deliv = np.clip(pv_kw - over, 0.0, pv_kw)              # curtail PV by the overshoot
    with np.errstate(divide="ignore", invalid="ignore"):
        wmax = np.where(pv_kw > 1e-9, np.clip(100.0 * pv_deliv / pv_kw, 0.0, 100.0), 100.0)
    return wmax, pv_deliv


def export_from_pcc(p_est_bus0_mw):
    """Net export to grid (kW) from the PCC/slack active-power estimate (MW)."""
    return -np.asarray(p_est_bus0_mw, dtype=float) * 1000.0
