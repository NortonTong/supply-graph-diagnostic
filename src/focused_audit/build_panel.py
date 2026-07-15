from __future__ import annotations
import argparse
from pathlib import Path
from focused_audit.common import OUT, config_path, frame_fingerprint, refuse_overwrite, write_json
from focused_audit.preprocessing import make_panel

def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--config", type=Path, default=config_path()); parser.add_argument("--force", action="store_true")
    args = parser.parse_args(); args.config.read_text(encoding="utf-8")
    path = OUT / "preprocessed" / "panel.parquet"; refuse_overwrite(path, args.force)
    panel, metadata, memberships = make_panel(); path.parent.mkdir(parents=True, exist_ok=True); panel.to_parquet(path, index=False)
    metadata.to_parquet(OUT / "preprocessed" / "metadata.parquet", index=False)
    write_json(OUT / "preprocessed" / "memberships.json", memberships)
    write_json(OUT / "ledgers" / "panel.json", {"rows": len(panel), "products": panel.node_id.nunique(), "days": panel.date.nunique(), "fingerprint": frame_fingerprint(panel, ["node_id", "date"])})
    print(path)
if __name__ == "__main__": main()
