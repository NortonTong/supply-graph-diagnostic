from __future__ import annotations
import argparse
from pathlib import Path
from focused_audit.common import Config,config_path,ensure_requested
from focused_audit.controls import build_graph_control
def main():
 p=argparse.ArgumentParser();p.add_argument("--config",type=Path,default=config_path());p.add_argument("--horizon",type=int,required=True);p.add_argument("--lag-window",type=int,required=True);p.add_argument("--seed",type=int,required=True);p.add_argument("--force",action="store_true");a=p.parse_args();c=Config.load(a.config);ensure_requested(c,a.horizon,a.lag_window);print(build_graph_control("degree_preserving",c,a.horizon,a.lag_window,a.seed))
if __name__=="__main__":main()
