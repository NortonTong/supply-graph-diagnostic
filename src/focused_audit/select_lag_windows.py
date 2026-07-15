from __future__ import annotations
import argparse, json
from pathlib import Path
from focused_audit.common import Config, OUT, config_path, write_json
from focused_audit.modeling import load_tuning
def main()->None:
    p=argparse.ArgumentParser(); p.add_argument("--config",type=Path,default=config_path()); p.add_argument("--seed",type=int); p.add_argument("--force",action="store_true"); a=p.parse_args(); c=Config.load(a.config); seed=c.tuning_seed if a.seed is None else a.seed; selected={}
    for h in c.horizons:
        candidates=[load_tuning(h,l,seed) for l in c.lag_windows]; winner=min(candidates,key=lambda x:x["best"]["validation_mae"]); selected[str(h)]={"lag_window":winner["lag_window"],"validation_mae":winner["best"]["validation_mae"],"selection_model":"xgb_tabular","seed":seed}
    write_json(OUT/"tuning"/"selected_lag_windows.json",selected); print(json.dumps(selected,indent=2))
if __name__=="__main__": main()
