from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from focused_audit.common import Config,config_path,ensure_requested
from focused_audit.controls import control_path
from focused_audit.modeling import train_xgb_variant
def main():
 p=argparse.ArgumentParser();p.add_argument("--config",type=Path,default=config_path());p.add_argument("--horizon",type=int,required=True);p.add_argument("--lag-window",type=int,required=True);p.add_argument("--seed",type=int,required=True);p.add_argument("--control",choices=["random","degree_preserving","permuted"],required=True);p.add_argument("--force",action="store_true");a=p.parse_args();c=Config.load(a.config);ensure_requested(c,a.horizon,a.lag_window);path=control_path(a.control,a.horizon,a.lag_window,a.seed);frame=pd.read_parquet(path);print(train_xgb_variant(c,a.horizon,a.lag_window,a.seed,f"xgb_control_{a.control}",frame))
if __name__=="__main__":main()
