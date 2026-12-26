"""Phase-4 figure generator — reads the poisoned dataset DIRECTLY and produces the report
figures. Every number is computed live from the CSV, so the figures are reproducible and
auditable from the released dataset.

fig4 (v2) now shows the EXPORT-BASED CCI consequence (zero-export PF2 law, cci_model.py):
needless vs blocked vs no-flip, the energy damage in kWh, and the attack's forgery of the
CCI's perceived export across the zero-export cap.

Usage
-----
    python3 plot_phase4_figures.py Master_Microgrid_Spatial_Graph_poisoned_cci.csv

Memory-safe: reads ONLY the columns the figures need (usecols).

Authors: Ehsan Etesami and Mahsa Mirzaei, University of Genoa.
"""

import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CHI2_THRESHOLD = 23.685

plt.rcParams.update({
    "font.family": "serif", "font.size": 10, "figure.dpi": 140,
    "axes.grid": True, "grid.linestyle": ":", "grid.alpha": 0.5,
})
C_CLEAN = "#1f4e79"
C_ATK = "#7a1f2b"
C_THR = "#c1121f"
C_OK = "#2a9d8f"

WANT = ["Attack_Label", "Chi2_Statistic_J", "Chi2_Bad_Data_Flag",
        "Atk_TargetBus", "Atk_Direction", "Atk_Intensity_pct", "Atk_State_Shift_pu",
        "Atk_Operational_Effect", "Atk_Energy_Lost_kWh", "Atk_Excess_Export_kWh",
        "CCI_Export_true_kW", "CCI_Export_apparent_kW"]


def load(path):
    with open(path, "r") as f:
        header = f.readline().strip().split(",")
    use = [c for c in WANT if c in header]
    df = pd.read_csv(path, usecols=use)
    clean = df[df.Attack_Label == 0]
    atk = df[df.Attack_Label == 1]
    has_cci = "Atk_Operational_Effect" in df.columns
    print(f"[i] loaded {path}: {len(df)} rows | clean={len(clean)} attacked={len(atk)} "
          f"| CCI labels: {'yes' if has_cci else 'no'}")
    return df, clean, atk, has_cci


# ------------------------------------------------------------- figure 1 ------
def fig1_J_distribution(clean, atk, outdir="."):
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    Jc = clean["Chi2_Statistic_J"].clip(0, 50).values
    Ja = atk["Chi2_Statistic_J"].clip(0, 50).values
    atk_mean = atk["Chi2_Statistic_J"].mean()
    ax.hist(Jc, bins=25, range=(0, 50), density=True, color=C_CLEAN, alpha=0.75,
            label=f"clean rows (mean J = {clean['Chi2_Statistic_J'].mean():.2f})")
    if atk_mean < 2.0:
        ax.axvline(0.2, color=C_ATK, lw=3, label=f"attacked rows (all J≈0, n={len(atk):,})")
        note = "attacks sit at J≈0:\ninvisible to χ²"
    else:
        ax.hist(Ja, bins=25, range=(0, 50), density=True, color=C_ATK, alpha=0.6,
                label=f"attacked rows (mean J = {atk_mean:.2f}, n={len(atk):,})")
        note = "attacked and clean J\ncoincide: χ² is blind"
    ax.axvline(CHI2_THRESHOLD, color=C_THR, ls="--", lw=1.6, label=f"χ² threshold = {CHI2_THRESHOLD}")
    ax.set_xlabel("χ² detection statistic  J")
    ax.set_ylabel("normalised frequency")
    ax.set_title("(1) χ² statistic: clean vs attacked rows")
    ax.legend(fontsize=8.5, frameon=False)
    ax.annotate(note, xy=(11, 0.03), xytext=(28, 0.055), fontsize=8.5, color=C_ATK,
                arrowprops=dict(arrowstyle="->", color=C_ATK))
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(f"{outdir}/fig1_J_distribution.{e}", bbox_inches="tight", dpi=150 if e == "png" else None)
    plt.close(fig)


# ------------------------------------------------------------- figure 2 ------
def fig2_diversity(atk, outdir="."):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    counts = atk.Atk_TargetBus.value_counts().to_dict()
    buses = ["PV\n(Bus1)", "BESS\n(Bus2)", "Load\n(Bus3)"]
    vals = [counts.get(1, 0), counts.get(2, 0), counts.get(3, 0)]
    axes[0].bar(buses, vals, color=[C_CLEAN, C_OK, C_ATK])
    axes[0].set_title("(2a) attacks per target bus"); axes[0].set_ylabel("count")
    for i, v in enumerate(vals):
        axes[0].text(i, v + max(vals) * 0.01, f"{v/1000:.0f}k", ha="center", fontsize=9)
    d = atk.Atk_Direction.value_counts().to_dict()
    axes[1].bar(["drop", "rise"], [d.get("drop", 0), d.get("rise", 0)], color=[C_ATK, C_CLEAN])
    axes[1].set_title("(2b) attack direction"); axes[1].set_ylabel("count")
    axes[2].hist(atk.Atk_Intensity_pct.values, bins=20, range=(0, 20), color=C_OK)
    axes[2].set_title("(2c) forged-drop intensity spread")
    axes[2].set_xlabel("forged voltage change (%)"); axes[2].set_ylabel("count")
    fig.suptitle(f"Attack diversity across the poisoned dataset ({len(atk):,} attacked rows)",
                 fontweight="bold", y=1.03)
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(f"{outdir}/fig2_diversity.{e}", bbox_inches="tight", dpi=150 if e == "png" else None)
    plt.close(fig)


# ------------------------------------------------------------- figure 3 ------
def fig3_effectiveness(atk, outdir="."):
    s = atk.sample(min(400, len(atk)), random_state=0)
    x = s.Atk_Intensity_pct.values
    y = s.Atk_State_Shift_pu.values * 100
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.scatter(x, y, s=14, color=C_ATK, alpha=0.6, edgecolor="none")
    lim = max(x.max(), y.max())
    ax.plot([0, lim], [0, lim], ls="--", color=C_CLEAN, lw=1, label="ideal 1:1 (attack fully effective)")
    ax.set_xlabel("forged voltage change requested (%)")
    ax.set_ylabel("actual estimated-state shift (%)")
    ax.set_title("(3) attacks are EFFECTIVE: operator's estimate moves\n"
                 "with the forgery — yet χ² stayed silent for every point")
    ax.legend(fontsize=8.5, frameon=False)
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(f"{outdir}/fig3_effectiveness.{e}", bbox_inches="tight", dpi=150 if e == "png" else None)
    plt.close(fig)


# ------------------------------------------------------------- figure 4 (v2) -
def fig4_cci_consequence(df, atk, outdir="."):
    """EXPORT-BASED CCI consequence under the zero-export PF2 law:
    (4a) decision outcome counts (needless / blocked / no-flip),
    (4b) operational energy damage in kWh,
    (4c) how the attack forges the CCI's perceived export across the zero-export cap."""
    eff = atk["Atk_Operational_Effect"]
    n_need = int((eff == "needless_curtailment").sum())
    n_block = int((eff == "blocked_curtailment").sum())
    n_none = int((eff == "none").sum())
    e_lost = float(atk["Atk_Energy_Lost_kWh"].sum())
    e_exc = float(atk["Atk_Excess_Export_kWh"].sum())

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.6))

    # (4a) decision outcome — honest 3-way split
    labels = ["needless\ncurtailment", "blocked\ncurtailment", "no decision\nflip"]
    vals = [n_need, n_block, n_none]
    axes[0].bar(labels, vals, color=[C_ATK, C_CLEAN, "#b0b0b0"])
    axes[0].set_title("(4a) effect of the attack on the\nzero-export curtailment decision")
    axes[0].set_ylabel("attacked rows")
    for i, v in enumerate(vals):
        axes[0].text(i, v + max(vals) * 0.01, f"{v/1000:.0f}k" if v >= 1000 else f"{v}", ha="center", fontsize=9)

    # (4b) operational energy damage (kWh)
    axes[1].bar(["needless\ncurtailment", "blocked\nexcess export"], [e_lost, e_exc], color=[C_ATK, C_CLEAN])
    axes[1].set_title("(4b) operational energy damage")
    axes[1].set_ylabel("energy (kWh)")
    for i, v in enumerate([e_lost, e_exc]):
        lab = f"{v:.1f}" if v >= 1 else f"{v:.2f}"
        axes[1].text(i, v + max(e_lost, e_exc) * 0.01, lab, ha="center", fontsize=9)

    # (4c) forgery of perceived export across the cap
    if {"CCI_Export_true_kW", "CCI_Export_apparent_kW"}.issubset(atk.columns):
        s = atk.sample(min(1500, len(atk)), random_state=0)
        xt = s["CCI_Export_true_kW"].values
        xa = s["CCI_Export_apparent_kW"].values
        axes[2].scatter(xt, xa, s=8, alpha=0.4, color=C_ATK, edgecolor="none")
        lim = np.nanpercentile(np.abs(np.concatenate([xt, xa])), 99)
        axes[2].axhline(0, color="k", lw=0.8); axes[2].axvline(0, color="k", lw=0.8)
        axes[2].plot([-lim, lim], [-lim, lim], ls="--", color=C_OK, lw=1, label="honest (no forgery)")
        axes[2].set_xlim(-lim, lim); axes[2].set_ylim(-lim, lim)
        axes[2].set_xlabel("TRUE export seen by CCI (kW)")
        axes[2].set_ylabel("APPARENT export (forged, kW)")
        axes[2].set_title("(4c) the attack forges perceived export\n(points above y=0, x<0 → fake export → needless)")
        axes[2].legend(fontsize=8, frameon=False)
    else:
        axes[2].axis("off")

    fig.suptitle(f"CCI operational impact under zero-export PF2 "
                 f"(needless={n_need:,}, blocked={n_block:,}; {e_lost:.0f} kWh needless-curtailment loss)",
                 fontweight="bold", y=1.04)
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(f"{outdir}/fig4_cci_consequence.{e}", bbox_inches="tight", dpi=150 if e == "png" else None)
    plt.close(fig)


def main():
    if len(sys.argv) < 2:
        print("usage: python3 plot_phase4_figures.py <poisoned_cci.csv>"); sys.exit(1)
    df, clean, atk, has_cci = load(sys.argv[1])
    fig1_J_distribution(clean, atk)
    fig2_diversity(atk)
    fig3_effectiveness(atk)
    if has_cci:
        fig4_cci_consequence(df, atk)
    print("\n[i] figure numbers (computed live from the dataset):")
    print(f"    clean mean J          = {clean['Chi2_Statistic_J'].mean():.3f}")
    print(f"    clean false-alarm     = {(clean['Chi2_Bad_Data_Flag']==1).mean()*100:.2f}%")
    print(f"    attacked flagged      = {(atk['Chi2_Bad_Data_Flag']==1).mean()*100:.2f}%")
    if has_cci:
        vc = atk.Atk_Operational_Effect.value_counts().to_dict()
        print(f"    CCI consequence       = {vc}")
        print(f"    needless-curtail lost = {atk['Atk_Energy_Lost_kWh'].sum():.1f} kWh")
        print(f"    blocked excess export = {atk['Atk_Excess_Export_kWh'].sum():.2f} kWh")
    figs = "fig1_J_distribution, fig2_diversity, fig3_effectiveness"
    if has_cci:
        figs += ", fig4_cci_consequence"
    print(f"\n[i] wrote {figs} (.png/.pdf)")


if __name__ == "__main__":
    main()
