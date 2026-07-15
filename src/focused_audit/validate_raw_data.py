from __future__ import annotations
import argparse
from pathlib import Path
from focused_audit.common import OUT, config_path, write_json
from focused_audit.preprocessing import validate_raw

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=config_path())
    args = parser.parse_args(); args.config.read_text(encoding="utf-8")
    report = validate_raw()
    write_json(OUT / "ledgers" / "raw_data.json", report)
    print(report)
if __name__ == "__main__": main()
