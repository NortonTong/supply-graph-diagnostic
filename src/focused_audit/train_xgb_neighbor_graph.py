from __future__ import annotations
import argparse
from pathlib import Path
from focused_audit.common import Config, config_path, ensure_requested
from focused_audit.modeling import train_xgb_variant
def main()->None:
    p=argparse.ArgumentParser(); p.add_argument("--config",type=Path,default=config_path()); p.add_argument("--horizon",type=int,required=True); p.add_argument("--lag-window",type=int,required=True); p.add_argument("--seed",type=int,default=0); p.add_argument("--force",action="store_true"); a=p.parse_args(); c=Config.load(a.config); ensure_requested(c,a.horizon,a.lag_window); print(train_xgb_variant(c,a.horizon,a.lag_window,a.seed,"xgb_neighbor_graph"))
if __name__=="__main__": main()
