from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from focused_audit.common import Config,OUT,config_path,ensure_requested,model_dir
from focused_audit.modeling import columns_for,load_data,matrix,require_xgboost
def main():
 p=argparse.ArgumentParser();p.add_argument("--config",type=Path,default=config_path());p.add_argument("--horizon",type=int,required=True);p.add_argument("--lag-window",type=int,required=True);p.add_argument("--seed",type=int,default=0);p.add_argument("--force",action="store_true");a=p.parse_args();c=Config.load(a.config);ensure_requested(c,a.horizon,a.lag_window);XGB=require_xgboost();model=XGB();model.load_model(model_dir("xgb_neighbor_graph",a.horizon,a.lag_window,a.seed)/"model.json");frame,manifest=load_data(a.horizon,a.lag_window);test=frame[frame.split=="test"].copy();cols=columns_for(manifest,"xgb_neighbor_graph");base=mean_absolute_error(test.target,np.maximum(model.predict(matrix(test,cols)),0));rng=np.random.default_rng(a.seed);rows=[]
 for group in ("static_graph","neighbor_graph"):
  features=manifest["feature_groups"][group];permuted=test.copy()
  for feature in features:permuted[feature]=rng.permutation(permuted[feature].to_numpy())
  pmae=mean_absolute_error(test.target,np.maximum(model.predict(matrix(permuted,cols)),0));ablated=test.copy();ablated[features]=np.nan;amae=mean_absolute_error(test.target,np.maximum(model.predict(matrix(ablated,cols)),0));rows.append({"feature_group":group,"baseline_mae":base,"permutation_mae_increase":pmae-base,"missing_ablation_mae_increase":amae-base})
 out=pd.DataFrame(rows);(OUT/"analysis").mkdir(parents=True,exist_ok=True);path=OUT/"analysis"/f"graph_ablation_h{a.horizon}_l{a.lag_window}_seed{a.seed}.csv";out.to_csv(path,index=False);print(path)
if __name__=="__main__":main()
