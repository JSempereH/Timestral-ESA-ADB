import sys, numpy as np, pandas as pd
sys.path.insert(0,"scripts"); sys.path.insert(0,"src")
import bench_change as bc
from tsbench.changepoint import DAY
O=bc.OUT
H=pd.read_parquet(O/"hosts.parquet"); S=pd.read_parquet(O/"scenarios.parquet"); W=pd.read_parquet(O/"wander.parquet")
steady=set(W.host[W.wander_sigma<=1.0]); print("steady hosts",len(steady),"of",len(W))
# 1. injection check: realised shift of the 1-h mean vs requested magnitude (days 3-7 vs week before; steady hosts)
rows=[]
for s in S[S.kind.isin(["level","ramp"])].itertuples():
    hh=next(H[H.host==s.host].itertuples()); t,x,st=bc.load_host(hh)
    tb,y,_=bc._agg_series(hh,s,t,x,st,"1h"); tb0,y0,_=bc._agg_series(hh,S[S.sid==f"{s.host}-null"].iloc[0] if False else next(S[S.sid==f"{s.host}-null"].itertuples()),t,x,st,"1h")
    post=(tb>hh.t0+6*DAY)&(tb<=hh.t0+7*DAY)
    d=np.nanmedian((y-y0)[post])/hh.sigma
    rows.append((s.kind,s.mag,s.host in steady,s.sign*d if s.sign else d))
I=pd.DataFrame(rows,columns=["kind","mag","steady","dshift"])
print("\n[1] realised shift (day 7, signed toward the injected direction) in sigma, median [steady hosts | all]")
print(I.groupby(["kind","mag"]).apply(lambda g: pd.Series({"steady":g[g.steady].dshift.median(),"all":g.dshift.median(),"frac_below_half":(g.dshift<0.5*g.name[1]).mean()})).round(2).to_string())
# 2. muted channels per detector + paired-attribution loss, at the 1/30d operating point
M=bc.monitor_table(); op=bc.operating_points(M,S,H); C=pd.read_parquet(O/"calib_alarms.parquet")
nh=H.host.nunique()
sel=["ref-1h","ref-5min","clim-1h:res","5M-1h:res","5M-5min:emb","5M-5min-lag:7d","28M-1h:res"]
b=C[C.alarms==0].groupby(["detector","host"]).j.min().reset_index().groupby("detector").size()
print("\n[2] hosts muted (no silent threshold in the grid) out of",nh)
print((nh-b.reindex(sel)).fillna(nh).astype(int).to_string())
print("\n[3] large changes (level/ramp, mag 2) within 7 d at FA 1/30d: steady hosts | wandering | share of raw alarms discarded by the null-twin rule")
out=[]
for d in sel:
    o=op[(op.detector==d)&(op.target=="1/30d")]
    if o.empty: continue
    k=int(o.k.iloc[0]); m=M[(M.detector==d)&(M.kk==k)]
    twin=m[m.kind=="null"].set_index("host").delay_s
    inj=S[S.kind.isin(["level","ramp"])&(S.mag==2.0)][["sid","host","kind"]].merge(m[["sid","delay_s"]],on="sid",how="left")
    inj["nd"]=inj.host.map(twin); raw=inj.delay_s.notna(); kept=raw&~(inj.delay_s>=inj.nd)
    inj["det"]=kept; inj["st"]=inj.host.isin(steady)
    out.append((d,inj[inj.st].det.mean(),inj[~inj.st].det.mean(),1-kept.sum()/max(raw.sum(),1),k,float(o.fa_calib.iloc[0]),float(o.fa_test.iloc[0])))
print(pd.DataFrame(out,columns=["detector","steady","wandering","alarms_discarded","k","fa_calib","fa_test"]).round(2).to_string(index=False))
