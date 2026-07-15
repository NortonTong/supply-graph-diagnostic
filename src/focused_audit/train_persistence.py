from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from focused_audit.common import Config, config_path, ensure_requested, load_manifest, model_dir, prediction_frame, prediction_path, write_json
from focused_audit.modeling import load_data

def main() -> None:
    p=argparse.ArgumentParser(); p.add_argument("--config",type=Path,default=config_path()); p.add_argument("--horizon",type=int,required=True); p.add_argument("--lag-window",type=int,required=True); p.add_argument("--seed",type=int,default=0); p.add_argument("--force",action="store_true"); a=p.parse_args()
    c=Config.load(a.config); ensure_requested(c,a.horizon,a.lag_window); frame,_=load_data(a.horizon,a.lag_window); name="persistence"; rows=[]; metrics=[]
    for split in ("val","test"):
        part=frame[frame.split==split].copy(); pred=part["own_sales_order_lag1"].to_numpy(); rows.append(prediction_frame(part,pred,name,a.seed)); metrics.append({"model":name,"horizon":a.horizon,"lag_window":a.lag_window,"seed":a.seed,"split":split,"mae":mean_absolute_error(part.target,pred),"rmse":root_mean_squared_error(part.target,pred),"observations":len(part)})
    out=prediction_path(name,a.horizon,a.lag_window,a.seed); out.parent.mkdir(parents=True,exist_ok=True); pd.concat(rows).to_parquet(out,index=False); d=model_dir(name,a.horizon,a.lag_window,a.seed); d.mkdir(parents=True,exist_ok=True); pd.DataFrame(metrics).to_csv(d/"metrics.csv",index=False); write_json(d/"run_manifest.json",{"model":name,"source_feature":"own_sales_order_lag1","prediction_path":str(out)}); print(out)
if __name__=="__main__": main()
