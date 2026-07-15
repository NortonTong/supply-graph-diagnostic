from __future__ import annotations
import argparse, os, subprocess, sys
from pathlib import Path
from focused_audit.common import Config,ROOT,config_path

def call(module:str,*arguments:str)->None:
 env=os.environ.copy();env["PYTHONPATH"]=str(ROOT/"src")+os.pathsep+env.get("PYTHONPATH","")
 subprocess.run([sys.executable,"-m",f"focused_audit.{module}",*arguments],cwd=ROOT,env=env,check=True)
def main():
 p=argparse.ArgumentParser();p.add_argument("--config",type=Path,default=config_path());p.add_argument("--force",action="store_true");p.add_argument("--controls",action="store_true");p.add_argument("--xai",action="store_true");a=p.parse_args();c=Config.load(a.config);common=("--config",str(a.config));force=("--force",) if a.force else ()
 call("validate_raw_data",*common);call("build_panel",*common,*force);call("build_projected_graph",*common,*force)
 for h in c.horizons:
  for l in c.lag_windows:call("build_feature_store",*common,"--horizon",str(h),"--lag-window",str(l),*force);call("validate_feature_store",*common,"--horizon",str(h),"--lag-window",str(l));call("tune_xgb_tabular",*common,"--horizon",str(h),"--lag-window",str(l),"--seed","0",*force)
 call("select_lag_windows",*common,"--seed","0",*force)
 import json
 selected=json.loads((ROOT/"data"/"focused_audit"/"tuning"/"selected_lag_windows.json").read_text(encoding="utf-8"))
 for h,item in selected.items():
  l=str(item["lag_window"])
  for seed in c.seeds:
   s=str(seed);call("train_persistence",*common,"--horizon",h,"--lag-window",l,"--seed",s,*force);call("train_xgb_tabular",*common,"--horizon",h,"--lag-window",l,"--seed",s,*force);call("train_xgb_static_graph",*common,"--horizon",h,"--lag-window",l,"--seed",s,*force);call("train_xgb_neighbor_graph",*common,"--horizon",h,"--lag-window",l,"--seed",s,*force)
   if a.controls:
    for kind,module in (("random","build_random_graph_control"),("degree_preserving","build_degree_preserving_control"),("permuted","build_permuted_neighbor_control")):
     call(module,*common,"--horizon",h,"--lag-window",l,"--seed",s,*force);call("train_xgb_graph_control",*common,"--horizon",h,"--lag-window",l,"--seed",s,"--control",kind,*force)
  if a.xai:call("explain_graph_features",*common,"--horizon",h,"--lag-window",l,"--seed","0",*force);call("ablate_graph_features",*common,"--horizon",h,"--lag-window",l,"--seed","0",*force)
 for seed in c.seeds:
  s=str(seed);call("paired_bootstrap",*common,"--candidate","xgb_static_graph","--seed",s,*force);call("paired_bootstrap",*common,"--candidate","xgb_neighbor_graph","--seed",s,*force)
  if a.controls:
   for candidate in ("xgb_control_random","xgb_control_degree_preserving","xgb_control_permuted"):
    call("paired_bootstrap",*common,"--candidate",candidate,"--seed",s,*force)
 call("evaluate_predictions",*common,*force);call("build_paper_outputs",*common,*force)
if __name__=="__main__":main()
