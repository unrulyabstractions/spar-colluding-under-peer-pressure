"""Download and extract the single compact plot-data archive (~6.6 MB) from Hugging Face.

Gives every data file needed to regenerate all 47 paper figures (including all semantic map figures) without
downloading the multi-gigabyte raw study folders. Extracts into `for_paper/data/` and
`semantic_mapping/out/trajectories_2/`. The dataset is public, so no token is needed.

    make hf-pull-plot-data
    uv run python scripts/hf/pull_plot_data.py [--dest <dir>]

Direct single-file download (supports resume on flaky connections):
    curl -L -C - -o plot_data.tar.gz \\
      https://huggingface.co/datasets/unrulyabstractions/spar-colluding-under-peer-pressure/resolve/main/for_paper_data/plot_data.tar.gz
    tar -xzf plot_data.tar.gz
"""
from __future__ import annotations

import argparse
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from huggingface_hub import hf_hub_download  # noqa: E402

from scripts.hf.upload_runs_to_hf import REPO  # noqa: E402

REMOTE_PATH = "for_paper_data/plot_data.tar.gz"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", default=REPO, help="Hugging Face dataset repo id")
    ap.add_argument("--dest", type=Path, default=ROOT, help="destination repository root (default: repo root)")
    a = ap.parse_args(argv)

    archive = Path(hf_hub_download(repo_id=a.repo, filename=REMOTE_PATH, repo_type="dataset"))
    size_mb = archive.stat().st_size / (1024 * 1024)
    print(f"downloaded {REMOTE_PATH} ({size_mb:.2f} MB)")
    a.dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tf:
        members = tf.getmembers()
        tf.extractall(a.dest, filter="data")
    print(f"extracted {len(members)} files into {a.dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
