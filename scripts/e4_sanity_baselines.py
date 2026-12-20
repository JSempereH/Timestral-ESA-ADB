import sys, numpy as np, pandas as pd
sys.path.insert(0,"scripts"); sys.path.insert(0,"src")
import bench_change as bc, bench_change_baselines as bb
O=bc.OUT
H=pd.read_parquet(O/"hosts.parquet"); S=pd.read_parquet(O/"scenarios.parquet"); W=pd.read_parquet(O/"wander.parquet")
steady=set(W.host[W.wander_sigma<=1.0])
A=pd.concat([pd.read_parquet(p) for p in sorted(bb.BRAW.glob("*.parquet"))],ignore_index=True)
Cm=pd.concat([A[A.window=="calib"].drop(columns=["window","kind","delay_s"]),pd.read_parquet(O/"calib_alarms.parquet")])
Mo=pd.concat([A[A.window=="monitor"].drop(columns=["window"]),pd.read_parquet(O/"monitor.parquet")])
base=Cm[Cm.alarms==0].groupby(["detector","host"]).j.min().rename("base").reset_index()
M=Mo.merge(base,on=["detector","host"]); M["kk"]=M.j-M.base; M=M[M.kk.between(0,bc.K_MAX)]
op=bc.operating_points(M,S,H)
sel=["base-pca-fixed7:1h","base-pca-fixed26:1h","base-pca-fixed60:1h","base-loda:1h","base-hst:1h","chb-1h:res","ref-1h","clim-1h:res","5M-5min:emb","5M-1h:res"]
out=[]
for d in sel:
    o=op[(op.detector==d)&(op.target=="1/30d")]; k=int(o.k.iloc[0]); m=M[(M.detector==d)&(M.kk==k)]
    twin=m[m.kind=="null"].set_index("host").delay_s
    for lab,kinds in (("level+ramp, mag 2",["level","ramp"]),("amplitude/period/phase, largest",["amplitude","period","phase"]),("variance, largest",["variance"])):
        inj=S[S.kind.isin(kinds)]; inj=inj[inj.mag==inj.groupby("kind").mag.transform("max")][["sid","host"]].merge(m[["sid","delay_s"]],on="sid",how="left")
        inj["det"]=inj.delay_s.notna()&~(inj.delay_s>=inj.host.map(twin)); inj["st"]=inj.host.isin(steady)
        out.append((d,lab,inj[inj.st].det.mean(),inj[~inj.st].det.mean(),float(o.fa_test.iloc[0])))
T=pd.DataFrame(out,columns=["detector","change","steady","wandering","fa_test"])
print(T.pivot(index="detector",columns="change",values="steady").round(2).join(T.groupby("detector").fa_test.first().round(3)).loc[sel].to_string())
