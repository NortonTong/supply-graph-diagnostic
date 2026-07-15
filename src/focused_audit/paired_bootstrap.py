from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from focused_audit.common import Config,KEY_COLUMNS,OUT,config_path
from focused_audit.evaluate_predictions import load_predictions

def bootstrap_delta(paired:pd.DataFrame,reps:int,block:int,seed:int)->np.ndarray:
 rng=np.random.default_rng(seed);series_by_node=[group.sort_values("forecast_origin").error_delta.to_numpy() for _,group in paired.groupby("node_id")];draws=np.empty(reps)
 for r in range(reps):
  values=[]
  for index in rng.integers(0,len(series_by_node),size=len(series_by_node)):
   series=series_by_node[index];n=len(series)
   if not n:continue
   starts=rng.integers(0,n,size=max(1,int(np.ceil(n/block))));sample=np.concatenate([series[(s+np.arange(block))%n] for s in starts])[:n];values.extend(sample)
  draws[r]=np.mean(values)
 return draws
def main():
 p=argparse.ArgumentParser();p.add_argument("--config",type=Path,default=config_path());p.add_argument("--candidate",default="xgb_neighbor_graph");p.add_argument("--seed",type=int,default=0);p.add_argument("--replicates",type=int,help="Override the configured replicate count for smoke tests");p.add_argument("--force",action="store_true");a=p.parse_args();c=Config.load(a.config);data=load_predictions();data=data[(data.split=="test")&(data.seed==a.seed)];keys=[x for x in KEY_COLUMNS if x!="seed"]
 rows=[]
 for (h,l),group in data.groupby(["horizon","lag_window"]):
  base=group[group.model=="xgb_tabular"][keys+["y_true","y_pred"]].rename(columns={"y_pred":"base_pred"});cand=group[group.model==a.candidate][keys+["y_pred"]].rename(columns={"y_pred":"candidate_pred"});paired=base.merge(cand,on=keys,validate="one_to_one");paired["error_delta"]=(paired.y_true-paired.candidate_pred).abs()-(paired.y_true-paired.base_pred).abs();draws=bootstrap_delta(paired,a.replicates or c.bootstrap_replicates,c.bootstrap_block_length,a.seed+2026);baseline=(paired.y_true-paired.base_pred).abs().mean();delta=paired.error_delta.mean();relative=-delta/baseline;lo,hi=np.quantile(draws,[.025,.975]);rows.append({"candidate":a.candidate,"horizon":h,"lag_window":l,"seed":a.seed,"delta_mae":delta,"ci_low":lo,"ci_high":hi,"relative_improvement":relative,"probability_better":float((draws<0).mean()),"supported":bool(hi<0 and relative>=c.practical_improvement)})
 out=pd.DataFrame(rows);(OUT/"analysis").mkdir(parents=True,exist_ok=True);out.to_csv(OUT/"analysis"/f"paired_bootstrap_{a.candidate}_seed{a.seed}.csv",index=False);print(out.to_string(index=False))
if __name__=="__main__":main()
