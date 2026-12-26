"""verify_numbers.py  --  recompute EVERY attack-side headline number in the
Phase 4-5 report directly from the source datasets, so nothing is guessed.

Run INSIDE the phase4_attack folder:
    python3 verify_numbers.py

It reads the big CSVs in chunks (low memory). Takes a few minutes.
Paste the whole printed block back.

Authors: Ehsan Etesami and Mahsa Mirzaei, University of Genoa.
"""
import os, pandas as pd, numpy as np

CH = 500_000

POISONED = "Master_Microgrid_Spatial_Graph_poisoned_cci.csv"
NAIVE    = "Master_Microgrid_Spatial_Graph_level2_command.csv"
STEALTHY_CANDIDATES = [
    "Master_Microgrid_Spatial_Graph_level2_stealthy.csv",
    "results/L2_command_stealthy_final/Master_Microgrid_Spatial_Graph_level2_stealthy.csv",
]

print("="*64)
print("SECTION 4.2 (chi-squared blindness) + 4.3 (L1 consequence)")
print("source:", POISONED)
print("="*64)

cols = ["Attack_Label","Chi2_Statistic_J","Chi2_Bad_Data_Flag","Atk_Operational_Effect",
        "Atk_Energy_Lost_kWh","Atk_Excess_Export_kWh","CCI_Export_true_kW",
        "Solar_Available_kW","BESS_Active_Power_kW","Total_Demand_kW"]

jc_s=jc_n=ja_s=ja_n=0.0
fc_s=fc_n=fa_s=fa_n=0.0
eff={}
e_need=e_blk=0.0
exp_pos=exp_tot=0
# streaming Pearson on clean rows: export_true vs (PV+BESS-Demand)
n=sx=sy=sxx=syy=sxy=0.0
n_total=0

for ch in pd.read_csv(POISONED, usecols=cols, chunksize=CH):
    n_total += len(ch)
    lab = ch["Attack_Label"].astype(float).round().astype(int)
    c = lab==0; a = lab==1
    jc_s += ch.loc[c,"Chi2_Statistic_J"].sum(); jc_n += int(c.sum())
    ja_s += ch.loc[a,"Chi2_Statistic_J"].sum(); ja_n += int(a.sum())
    fc_s += ch.loc[c,"Chi2_Bad_Data_Flag"].astype(float).sum(); fc_n += int(c.sum())
    fa_s += ch.loc[a,"Chi2_Bad_Data_Flag"].astype(float).sum(); fa_n += int(a.sum())
    for k,v in ch.loc[a,"Atk_Operational_Effect"].value_counts().items():
        eff[k]=eff.get(k,0)+int(v)
    e_need += ch["Atk_Energy_Lost_kWh"].sum()
    e_blk  += ch["Atk_Excess_Export_kWh"].sum()
    exp_pos += int((ch["CCI_Export_true_kW"]>0).sum()); exp_tot += len(ch)
    cc = ch[c]
    x = cc["CCI_Export_true_kW"].to_numpy(float)
    y = (cc["Solar_Available_kW"]+cc["BESS_Active_Power_kW"]-cc["Total_Demand_kW"]).to_numpy(float)
    n+=len(x); sx+=x.sum(); sy+=y.sum(); sxx+=(x*x).sum(); syy+=(y*y).sum(); sxy+=(x*y).sum()

print(f"total rows in file         : {n_total:,}")
print(f"mean chi2 J  clean         : {jc_s/jc_n:.2f}   (n={jc_n:,})")
print(f"mean chi2 J  attacked      : {ja_s/ja_n:.2f}   (n={ja_n:,})")
print(f"chi2 flag %  clean         : {100*fc_s/fc_n:.2f}")
print(f"chi2 flag %  attacked      : {100*fa_s/fa_n:.2f}")
print("-- L1 consequence of attacked rows (Atk_Operational_Effect) --")
for k,v in sorted(eff.items(), key=lambda kv:-kv[1]):
    print(f"   {str(k):30s} {v:,}")
print(f"needless-curtailment energy: {e_need:.1f} kWh  (sum Atk_Energy_Lost_kWh)")
print(f"blocked-export energy      : {e_blk:.2f} kWh  (sum Atk_Excess_Export_kWh)")
print(f"rows with true export > 0  : {100*exp_pos/exp_tot:.1f}%  of all rows")
cov = (sxy - sx*sy/n); vx=(sxx-sx*sx/n); vy=(syy-sy*sy/n)
print(f"corr(export_true , PV+BESS-Demand) on clean rows: {cov/ (vx*vy)**0.5:.3f}")

print()
print("="*64)
print("SECTION 4.5 (command-path full-dataset cost)")
print("="*64)
def cost(path, label):
    el=ex=0.0; nrow=0
    for ch in pd.read_csv(path, usecols=["Energy_Lost_kWh","Excess_Export_kWh"], chunksize=CH):
        el+=ch["Energy_Lost_kWh"].sum(); ex+=ch["Excess_Export_kWh"].sum(); nrow+=len(ch)
    print(f"[{label}] {path}")
    print(f"   rows                    : {nrow:,}")
    print(f"   needless (Energy_Lost)  : {el:.1f} kWh")
    print(f"   blocked  (Excess_Export): {ex:.2f} kWh")
    print(f"   TOTAL                   : {el+ex:.1f} kWh")

cost(NAIVE, "NAIVE")
st = next((p for p in STEALTHY_CANDIDATES if os.path.exists(p)), None)
if st: cost(st, "STEALTHY")
else:  print("STEALTHY csv not found; checked:", STEALTHY_CANDIDATES)

print()
print("Done. Paste everything above back.")
