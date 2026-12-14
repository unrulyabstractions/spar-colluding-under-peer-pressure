"""Download the precomputed semantic map files (~14 MB) from Hugging Face into semantic_mapping/out/trajectories_2/.

Lists only the `semantic_mapping/` subfolder on the Hub (avoids listing the full 600+ GB dataset) and downloads each
file into place. The dataset is public, so no token is needed.

    make hf-pull-semantic
    uv run python scripts/hf/pull_semantic_from_hf.py [--dest <dir>] [--dry-run]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from huggingface_hub import HfApi, RepoFile, hf_hub_download  # noqa: E402

from scripts.hf.upload_runs_to_hf import REPO  # noqa: E402

PREFIX = "semantic_mapping"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", default=REPO, help="Hugging Face dataset repo id")
    ap.add_argument("--dest", type=Path, default=ROOT, help="destination repository root (default: repo root)")
    ap.add_argument("--dry-run", action="store_true", help="list files and sizes without downloading")
    a = ap.parse_args(argv)

    api = HfApi()
    files = sorted(
        (e for e in api.list_repo_tree(a.repo, path_in_repo=PREFIX, recursive=True, repo_type="dataset")
         if isinstance(e, RepoFile)),
        key=lambda e: e.path,
    )
    total_mb = sum(e.size for e in files) / (1024 * 1024)
    print(f"{len(files)} files ({total_mb:.2f} MB) under {PREFIX}/ in {a.repo}")
    if a.dry_run:
        for e in files:
            print(f"  {e.path:65s} {e.size / 1024:8.1f} KB")
        return 0

    for e in files:
        out = Path(hf_hub_download(repo_id=a.repo, filename=e.path, repo_type="dataset", local_dir=a.dest))
        print(f"  downloaded {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
