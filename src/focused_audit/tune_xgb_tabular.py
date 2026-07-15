from __future__ import annotations
import argparse
from dataclasses import replace
from pathlib import Path
from focused_audit.common import Config, config_path, ensure_requested
from focused_audit.modeling import tune_tabular
def main()->None:
    p=argparse.ArgumentParser(); p.add_argument("--config",type=Path,default=config_path()); p.add_argument("--horizon",type=int,required=True); p.add_argument("--lag-window",type=int,required=True); p.add_argument("--seed",type=int,default=0); p.add_argument("--quick",action="store_true",help="Use the first hyperparameter combination for a smoke test"); p.add_argument("--force",action="store_true"); a=p.parse_args(); c=Config.load(a.config); ensure_requested(c,a.horizon,a.lag_window)
    if a.quick: c=replace(c,xgb_search={key:[values[0]] for key,values in c.xgb_search.items()})
    print(tune_tabular(c,a.horizon,a.lag_window,a.seed)["best"])
if __name__=="__main__": main()
