from __future__ import annotations

import argparse
import importlib.metadata
import platform
import subprocess
import sys
from pathlib import Path

from focused_audit.common import (
    Config,
    RAW,
    ROOT,
    config_fingerprint,
    config_path,
    file_sha256,
    refuse_overwrite,
    revision_root,
    write_json,
)


PACKAGES = [
    "numpy",
    "pandas",
    "scikit-learn",
    "xgboost",
    "networkx",
    "pyarrow",
    "matplotlib",
    "shap",
    "statsmodels",
    "torch",
    "torch_geometric",
    "torch_geometric_temporal",
]


def package_versions() -> dict[str, str | None]:
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def file_hashes(root: Path, patterns: list[str]) -> dict[str, str]:
    out = {}
    for pattern in patterns:
        for path in sorted(root.glob(pattern)):
            if path.is_file():
                out[str(path.relative_to(ROOT))] = file_sha256(path)
    return out


def path_exists(paths: list[Path]) -> dict[str, bool]:
    return {str(path.relative_to(ROOT)): path.exists() for path in paths}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build reproducibility manifest for legacy and reviewer-revision SG-24 runs.")
    parser.add_argument("--config", type=Path, default=config_path())
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--command", action="append", default=[])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    config = Config.load(args.config)
    out_dir = args.out_dir or revision_root(config)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "reproducibility_manifest.json"
    refuse_overwrite(manifest_path, args.force)
    raw_patterns = [
        "Nodes/*.csv",
        "Temporal Data/Unit/*.csv",
        "Temporal Data/Weight/*.csv",
        "Edges/*.csv",
    ]
    legacy_outputs = [
        ROOT / "data" / "focused_audit" / "paper_outputs" / "main_results_summary.csv",
        ROOT / "data" / "focused_audit" / "paper_outputs" / "rq1_summary.csv",
        ROOT / "reviewer_completion_outputs" / "paper_tables" / "reviewer_completion_report.md",
    ]
    revision_outputs = [
        revision_root(config) / "graph_construction" / "graph_construction_report.md",
        revision_root(config) / "fair_tuning" / "fair_tuning_report.md",
        revision_root(config) / "sparsification" / "sparsification_report.md",
        revision_root(config) / "original_verification" / "original_results_verification.md",
        revision_root(config) / "full_grid_completion" / "completion_index.md",
    ]
    write_json(
        manifest_path,
        {
            "python": sys.version,
            "platform": platform.platform(),
            "config_path": str(args.config),
            "config_sha256": config_fingerprint(config),
            "git_commit": git_commit(),
            "commands": args.command,
            "package_versions": package_versions(),
            "raw_data_hashes": file_hashes(RAW, raw_patterns),
            "legacy_outputs": path_exists(legacy_outputs),
            "reviewer_revision_outputs": path_exists(revision_outputs),
        },
    )
    print(manifest_path)


if __name__ == "__main__":
    main()
