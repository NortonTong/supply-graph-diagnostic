from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from focused_audit.common import Config,OUT,config_path,ensure_requested,model_dir
from focused_audit.modeling import columns_for,load_data,matrix,require_xgboost
def main():
 p=argparse.ArgumentParser();p.add_argument("--config",type=Path,default=config_path());p.add_argument("--horizon",type=int,required=True);p.add_argument("--lag-window",type=int,required=True);p.add_argument("--seed",type=int,default=0);p.add_argument("--force",action="store_true");a=p.parse_args();c=Config.load(a.config);ensure_requested(c,a.horizon,a.lag_window)
 try:import shap
 except ImportError as exc:raise RuntimeError("Install requirements-audit.txt before running SHAP") from exc
 XGB=require_xgboost();model=XGB();model.load_model(model_dir("xgb_neighbor_graph",a.horizon,a.lag_window,a.seed)/"model.json");frame,manifest=load_data(a.horizon,a.lag_window);test=frame[frame.split=="test"].sample(n=min(2000,(frame.split=="test").sum()),random_state=a.seed);cols=columns_for(manifest,"xgb_neighbor_graph");values=np.asarray(shap.TreeExplainer(model).shap_values(matrix(test,cols)));rows=[]
 for group,features in manifest["feature_groups"].items():
  selected=[cols.index(f) for f in features if f in cols];rows.append({"horizon":a.horizon,"lag_window":a.lag_window,"seed":a.seed,"feature_group":group,"mean_abs_shap":float(np.abs(values[:,selected]).sum(axis=1).mean()) if selected else 0.0})
 out=pd.DataFrame(rows);(OUT/"analysis").mkdir(parents=True,exist_ok=True);path=OUT/"analysis"/f"shap_groups_h{a.horizon}_l{a.lag_window}_seed{a.seed}.csv";out.to_csv(path,index=False);print(path)
if __name__=="__main__":main()
