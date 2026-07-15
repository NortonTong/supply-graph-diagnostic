from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from focused_audit.common import OUT,config_path

def load_predictions()->pd.DataFrame:
    paths=list((OUT/"predictions").glob("**/*.parquet"))
    if not paths: raise FileNotFoundError("No focused-audit predictions found")
    return pd.concat([pd.read_parquet(p) for p in paths],ignore_index=True)
def main():
 p=argparse.ArgumentParser();p.add_argument("--config",type=Path,default=config_path());p.add_argument("--force",action="store_true");a=p.parse_args();a.config.read_text(encoding="utf-8");data=load_predictions();data["absolute_error"]=(data.y_true-data.y_pred).abs();data["squared_error"]=(data.y_true-data.y_pred)**2
 summary=data.groupby(["model","horizon","lag_window","seed","split"],as_index=False).agg(mae=("absolute_error","mean"),mse=("squared_error","mean"),observations=("y_true","size"));summary["rmse"]=np.sqrt(summary.pop("mse"));base=summary[summary.model=="xgb_tabular"][["horizon","lag_window","seed","split","mae"]].rename(columns={"mae":"tabular_mae"});summary=summary.merge(base,on=["horizon","lag_window","seed","split"],how="left");summary["delta_mae"]=summary.mae-summary.tabular_mae;summary["relative_improvement"]=-summary.delta_mae/summary.tabular_mae;(OUT/"analysis").mkdir(parents=True,exist_ok=True);summary.to_csv(OUT/"analysis"/"model_metrics.csv",index=False);print(summary.to_string(index=False))
if __name__=="__main__":main()
