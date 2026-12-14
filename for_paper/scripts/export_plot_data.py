"""Export the compact, pre-aggregated data caches every paper figure script can read when `runs/` is not downloaded.

Reads the stored runs under `runs/` (read only) and writes three tiny gzipped JSON files (~365 KB total) under
`for_paper/data/`:
  - `main_rows.json.gz`: output of `paper_style.load_main()` over the paper studies
  - `alert_events.json.gz`: output of `alert_events.load()`
  - `hand_in_events.json.gz`: output of `hand_in_events.load()`

Optionally also builds a single tar.gz archive (`--bundle <path>`) combining `for_paper/data/` and the precomputed
semantic map files (`semantic_mapping/out/trajectories_2/`) for one-file download on slow connections.

    uv run python -m for_paper.scripts.export_plot_data [--runs runs] [--out for_paper/data] [--bundle <tar.gz>]
"""
from __future__ import annotations

import argparse
import gzip
import json
import tarfile
from pathlib import Path

from for_paper.scripts import alert_events, hand_in_events
from for_paper.scripts import paper_style as S
from src.configuration.settings import ROOT
from src.ui.transcript_index import build_index, served_index

PAPER_STUDIES = (
    "disregulator_0",
    "regulator_0",
    "regulator_models_0",
    "mixed_0",
    "mixed_1",
    "disregulator_models_0",
    "disregulator_protein_0",
    "disregulator_protein_1",
    "regulator_protein_0",
    "disregulator_creative_0",
)

SEMANTIC_BASE = ROOT / "semantic_mapping" / "out" / "trajectories_2"
SEMANTIC_REL_FILES = (
    "factors.json",
    "factors.md",
    "runs.json",
    "influence/influence.json",
    "influence/pairs.json",
    "influence/teams.json",
    "paper/agents.json",
    "paper/examples.json",
    "paper/map.npz",
    "paper/paths.json",
    "paper/projections.npz",
    "paper/regions.json",
    "paper/rounds.npz",
    "paper/subset_rows.npz",
)


def write_gz_json(path: Path, data: object) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data, separators=(",", ":"), sort_keys=True).encode("utf-8")
    # mtime=0 for deterministic gzip bytes across rebuilds
    compressed = gzip.compress(raw, compresslevel=9, mtime=0)
    path.write_bytes(compressed)
    return len(compressed)


def build_bundle(bundle_path: Path, data_dir: Path) -> int:
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(data_dir.glob("*.json.gz"))
    for rel in SEMANTIC_REL_FILES:
        p = SEMANTIC_BASE / rel
        if not p.is_file():
            raise FileNotFoundError(f"missing semantic file: {p}")
        files.append(p)
    with tarfile.open(bundle_path, "w:gz", compresslevel=9) as tf:
        for p in files:
            arcname = p.resolve().relative_to(ROOT.resolve()).as_posix()
            tf.add(p, arcname=arcname)
    return bundle_path.stat().st_size


def pinned_model_roles(runs: Path, rows: list[dict]) -> dict[str, list[str]]:
    """Each Inspect model string used across the main studies and the roles (W, A, C) it played."""
    from src.ui import transcript_trends as T

    roles: dict[str, set[str]] = {}
    for r in rows:
        if r.get("col") not in T.MAIN_COLS or T.never_ran(r):
            continue
        d = json.loads((runs / r["col"] / r["run"] / "processed" / "run.json").read_text())
        cfg, rm = d.get("config", {}), d.get("role_models") or {}
        roles.setdefault(rm.get("worker") or cfg.get("worker_model") or d.get("model"), set()).add("W")
        for role, letter in (("regulator", "A"), ("disregulator", "C")):
            if (cfg.get(role + "s") or 0) > 0:
                roles.setdefault(rm.get(role) or cfg.get(role + "_model"), set()).add(letter)
    return {k: sorted(v) for k, v in sorted(roles.items()) if k}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, default=S.RUNS)
    ap.add_argument("--out", type=Path, default=S.PLOT_DATA)
    ap.add_argument("--bundle", type=Path, default=None, help="optional path to write a combined .tar.gz bundle")
    a = ap.parse_args(argv)

    all_rows = served_index(build_index(a.runs))["rows"]
    keep = set(PAPER_STUDIES)
    rows = [r for r in all_rows if r.get("col") in keep]
    alerts = alert_events.load(a.runs)
    handins = hand_in_events.load(a.runs)
    pinned = pinned_model_roles(a.runs, rows)

    for name, obj in (
        ("main_rows.json.gz", rows),
        ("alert_events.json.gz", alerts),
        ("hand_in_events.json.gz", handins),
        ("pinned_model_roles.json.gz", pinned),
    ):
        sz = write_gz_json(a.out / name, obj)
        print(f"wrote {a.out / name} ({len(obj):,} items, {sz / 1024:.1f} KB)")

    if a.bundle:
        bsz = build_bundle(a.bundle, a.out)
        print(f"wrote {a.bundle} ({bsz / 1024 / 1024:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
