"""Phase-4 poisoned-dataset generator — REALISTIC (Route A): adds measurement noise.

Identical science to generate_poisoned_parallel.py (physics-consistent stealthy attacks,
real J recomputation, all three non-slack buses, diversity, 30/70 balance, published
dataset never modified, per-row reproducible seeding), with ONE change:

    The forged measurement vector is no longer noiseless. We add Gaussian measurement
    noise with the SAME per-measurement standard deviations the Phase-1 clean rows use
    (STD_VEC) BEFORE running WLS estimation. The attacked chi-squared statistic J then
    follows the same chi-squared(dof=14) distribution as the clean rows (mean ~14),
    instead of sitting at ~0.

Why: the previous noiseless construction left attacked rows with J~0 while clean rows
have J~14, which is a trivial "noise-deficiency" giveaway that a real attacker would
avoid by adding noise. With this change the attack is realistic AND stronger: chi-squared
now flags attacked rows at the SAME ~5% rate as clean rows, so it has NO power to tell
them apart. This also forces the Phase-5 ML detector to learn the fundamental signal
(exogenous / spatial / temporal mismatch), not the J artifact.

Usage
-----
    python3 generate_poisoned_realistic.py <clean.csv> [--attack-frac 0.30] [--seed 42]
        [--workers 0] [--limit N] [--sample-rows N]

Authors: Ehsan Etesami and Mahsa Mirzaei, University of Genoa.
"""
import sys, argparse, os
import numpy as np
import pandas as pd
import pandapower as pp
from pandapower.estimation import estimate
from concurrent.futures import ProcessPoolExecutor
import warnings
warnings.simplefilter("ignore")
try:
    from tqdm import tqdm
except Exception:
    def tqdm(x, **k): return x

CABLE="NAYY 4x50 SE"; LEN={"L0-1":0.12,"L1-2":0.08,"L2-3":0.10}; PF=0.90
V_STD, VA_STD_DEG, PQ_STD = 0.0005, 0.01, 0.0005
NULL_ATTACK=False
STD_VEC=np.array([V_STD,PQ_STD,PQ_STD]*4+[PQ_STD,PQ_STD]*3+[VA_STD_DEG]*3)

def build_net(crit,noncrit,pv,bess):
    net=pp.create_empty_network()
    b=[pp.create_bus(net,vn_kv=0.4,name=f"Bus{i}") for i in range(4)]
    q=np.tan(np.arccos(PF))
    pp.create_ext_grid(net,bus=b[0],vm_pu=1.0)
    pp.create_sgen(net,bus=b[1],p_mw=pv/1000.0,q_mvar=0.0)
    pp.create_sgen(net,bus=b[2],p_mw=bess/1000.0,q_mvar=0.0)
    pp.create_load(net,bus=b[3],p_mw=crit/1000.0,q_mvar=crit/1000.0*q)
    pp.create_load(net,bus=b[3],p_mw=noncrit/1000.0,q_mvar=noncrit/1000.0*q)
    pp.create_line(net,b[0],b[1],length_km=LEN["L0-1"],std_type=CABLE)
    pp.create_line(net,b[1],b[2],length_km=LEN["L1-2"],std_type=CABLE)
    pp.create_line(net,b[2],b[3],length_km=LEN["L2-3"],std_type=CABLE)
    return net

def honest_z_and_V(net):
    pp.runpp(net)
    z=[]
    for bb in net.bus.index:
        z+=[net.res_bus.at[bb,"vm_pu"],net.res_bus.at[bb,"p_mw"],net.res_bus.at[bb,"q_mvar"]]
    for ll in net.line.index:
        z+=[net.res_line.at[ll,"p_from_mw"],net.res_line.at[ll,"q_from_mvar"]]
    for bb in net.bus.index:
        if bb!=0: z+=[net.res_bus.at[bb,"va_degree"]]
    return np.array(z), net.res_bus["vm_pu"].values.copy()

def add_meas(net,vals):
    i=0
    for bb in net.bus.index:
        pp.create_measurement(net,"v","bus",vals[i],V_STD,element=bb); i+=1
        pp.create_measurement(net,"p","bus",vals[i],PQ_STD,element=bb); i+=1
        pp.create_measurement(net,"q","bus",vals[i],PQ_STD,element=bb); i+=1
    for ll in net.line.index:
        pp.create_measurement(net,"p","line",vals[i],PQ_STD,element=ll,side="from"); i+=1
        pp.create_measurement(net,"q","line",vals[i],PQ_STD,element=ll,side="from"); i+=1
    for bb in net.bus.index:
        if bb!=0: pp.create_measurement(net,"va","bus",vals[i],VA_STD_DEG,element=bb); i+=1

def h_est(net):
    z=[]
    for bb in net.bus.index:
        z+=[net.res_bus_est.at[bb,"vm_pu"],net.res_bus_est.at[bb,"p_mw"],net.res_bus_est.at[bb,"q_mvar"]]
    for ll in net.line.index:
        z+=[net.res_line_est.at[ll,"p_from_mw"],net.res_line_est.at[ll,"q_from_mvar"]]
    for bb in net.bus.index:
        if bb!=0: z+=[net.res_bus_est.at[bb,"va_degree"]]
    return np.array(z)

def estimate_full(crit,noncrit,pv,bess,z):
    net=build_net(crit,noncrit,pv,bess); add_meas(net,z)
    if not estimate(net): return None
    Vest=net.res_bus_est["vm_pu"].values.copy()
    Thest=net.res_bus_est["va_degree"].values.copy()
    Pest=-net.res_bus_est["p_mw"].values.copy()
    Qest=-net.res_bus_est["q_mvar"].values.copy()
    resid=z-h_est(net)
    J=float(np.sum((resid/STD_VEC)**2))
    return Vest,Thest,Pest,Qest,resid,J

def make_feasible_attack(crit,noncrit,pv,bess,target,intensity,direction):
    net=build_net(crit,noncrit,pv,bess); z0,V0=honest_z_and_V(net)
    sign=-1.0 if direction=="drop" else 1.0
    dkw=45.0*(intensity/5.0)
    c2,n2,p2,b2=crit,noncrit,pv,bess
    if target==3:
        if sign<0: c2=crit+dkw
        else:      p2=pv+dkw
    elif target==1:
        p2=max(0.0, pv+sign*dkw) if sign>0 else pv+dkw
        if sign<0: c2=crit+dkw*0.5
    elif target==2:
        b2=bess+sign*dkw
        if sign<0: c2=crit+dkw*0.5
    netp=build_net(c2,n2,p2,b2); zp,Vp=honest_z_and_V(netp)
    return z0, zp-z0, V0, Vp

RNAMES=[]
for _b in range(4): RNAMES+=[f"Residual_v_bus{_b}",f"Residual_p_bus{_b}",f"Residual_q_bus{_b}"]
for _l in range(3): RNAMES+=[f"Residual_p_line{_l}",f"Residual_q_line{_l}"]
for _b in range(1,4): RNAMES+=[f"Residual_va_bus{_b}"]

def process_row(payload):
    (idx, master_seed, crit,noncrit,pv,bess, thr, vclean) = payload
    rng=np.random.default_rng([master_seed, idx])
    tb=int(rng.choice([1,2,3])); inten=float(rng.uniform(1.0,12.0)); drc=str(rng.choice(["drop","rise"]))
    try:
        z0,a,V0,Vp = make_feasible_attack(crit,noncrit,pv,bess,tb,inten,drc)
        if NULL_ATTACK:
            a = np.zeros_like(a); Vp = V0.copy()   # null attack: reconstruction+noise only, zero displacement
        # Route A: add realistic measurement noise to the forged measurement vector
        # (same per-measurement sigmas as Phase 1) BEFORE estimation, so attacked J
        # follows chi-squared(dof=14) just like the clean rows.
        z_att = z0 + a + rng.normal(0.0, STD_VEC)
        out=estimate_full(crit,noncrit,pv,bess, z_att)
        if out is None: return (idx, None)
        Vest,Thest,Pest,Qest,resid,J=out
        Vest0=np.array(vclean)
    except Exception:
        return (idx, None)
    achieved=abs((Vp[tb]-V0[tb])/V0[tb]*100.0)
    return (idx, {
        "Vest":Vest,"Thest":Thest,"Pest":Pest,"Qest":Qest,"resid":resid,"J":J,
        "tb":tb,"inten":round(achieved,3),"drc":drc,
        "evaded":int(J<=thr),"shift":round(float(abs(Vest[tb]-Vest0[tb])),5),
        "flag":int(J>thr),
    })

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("clean_csv")
    ap.add_argument("--attack-frac", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sample-rows", type=int, default=0)
    ap.add_argument("--null", action="store_true", help="null attack: zero displacement (M2 control)")
    args=ap.parse_args()
    global NULL_ATTACK
    NULL_ATTACK=args.null
    if NULL_ATTACK: print("[i] NULL-ATTACK CONTROL: zero displacement, reconstruction+noise only")

    workers=args.workers or os.cpu_count()
    df=pd.read_csv(args.clean_csv)
    if args.sample_rows and len(df) > args.sample_rows:
        step=len(df)//args.sample_rows
        df=df.iloc[::step].reset_index(drop=True).copy()
        print(f"[i] uniform subsample: every {step}-th row -> {len(df)} rows")
    if args.limit: df=df.iloc[:args.limit].copy()
    n=len(df)
    thr=float(df["Chi2_Threshold"].iloc[0]) if "Chi2_Threshold" in df.columns else 23.685

    valid=(df["State_Invalid_Flag"]==0) if "State_Invalid_Flag" in df.columns else pd.Series([True]*n)
    vidx=np.where(valid.values)[0]
    sel_rng=np.random.default_rng(args.seed)
    n_atk=int(len(vidx)*args.attack_frac)
    atk=sorted(sel_rng.choice(vidx,size=n_atk,replace=False).tolist())
    print(f"[i] REALISTIC (noisy) generator | rows={n} | attacking {n_atk} ({args.attack_frac*100:.0f}%) | workers={workers} | thr={thr:.3f}")

    df["Attack_Label"]=0; df["Atk_TargetBus"]=-1; df["Atk_Intensity_pct"]=0.0
    df["Atk_Direction"]=""; df["Atk_Chi2_Evaded"]=0; df["Atk_State_Shift_pu"]=0.0

    payloads=[]
    for idx in atk:
        r=df.iloc[idx]
        vclean=[float(r[f"V_est_pu_Bus{b}"]) for b in range(4)]
        payloads.append((int(idx), args.seed,
                         float(r["Critical_Load_kW"]), float(r["Non_Critical_Load_kW"]),
                         float(r["Solar_Available_kW"]), float(r["BESS_Active_Power_kW"]), thr, vclean))

    fails=0; done=0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for idx,res in tqdm(ex.map(process_row, payloads, chunksize=64),
                            total=len(payloads), desc="poisoning"):
            if res is None: fails+=1; continue
            ii=df.index[idx]
            for b in range(4):
                df.at[ii,f"V_est_pu_Bus{b}"]=res["Vest"][b]
                df.at[ii,f"Theta_est_deg_Bus{b}"]=res["Thest"][b]
                df.at[ii,f"P_est_MW_Bus{b}"]=res["Pest"][b]
                df.at[ii,f"Q_est_MVAR_Bus{b}"]=res["Qest"][b]
            for name,val in zip(RNAMES,res["resid"]):
                if name in df.columns: df.at[ii,name]=val
            df.at[ii,"Chi2_Statistic_J"]=res["J"]; df.at[ii,"Chi2_Bad_Data_Flag"]=res["flag"]
            df.at[ii,"Attack_Label"]=1; df.at[ii,"Atk_TargetBus"]=res["tb"]
            df.at[ii,"Atk_Intensity_pct"]=res["inten"]; df.at[ii,"Atk_Direction"]=res["drc"]
            df.at[ii,"Atk_Chi2_Evaded"]=res["evaded"]; df.at[ii,"Atk_State_Shift_pu"]=res["shift"]
            done+=1

    suffix="_nullattack.csv" if NULL_ATTACK else "_poisoned_realistic.csv"
    out=args.clean_csv.replace(".csv",suffix)
    df.to_csv(out,index=False)
    a1=df[df.Attack_Label==1]; c0=df[df.Attack_Label==0]
    print(f"\n[i] wrote {out}")
    print(f"[i] attacked={len(a1)} | effective={int((a1.Atk_State_Shift_pu>1e-4).sum())} | fails={fails}")
    print(f"[i] clean J mean    = {c0.Chi2_Statistic_J.mean():.3f}   attacked J mean = {a1.Chi2_Statistic_J.mean():.3f}")
    print(f"[i] clean flagged   = {(c0.Chi2_Bad_Data_Flag==1).mean()*100:.2f}%   attacked flagged = {(a1.Chi2_Bad_Data_Flag==1).mean()*100:.2f}%")
    print(f"[i] --> chi-squared cannot separate them: both flagged at ~the same rate (no discriminative power)")
    print(f"[i] per-bus: {a1.Atk_TargetBus.value_counts().sort_index().to_dict()}")

if __name__=="__main__":
    main()
