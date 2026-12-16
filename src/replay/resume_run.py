"""Resume a run that crashed: run it again through the normal path, every recorded model call answered from its eval log,
until each agent stands where the crash left it, then go on live.

    python -m src resume runs/<study>/<run> --dry-run       # play the record back, no key, no model call, no run folder
    python -m src resume runs/<study>/<run> [--set cost_limit_usd=15]

The launch is the recorded one (run.json "launch": the cell's module and its arguments), so the agents' IDs, the deal
and every text come out as they did; the task built is compared with the recorded one and any difference --set did not
ask for refuses. The resumed run gets a folder of its own, <run>_resume<N>; the crashed run is only read. Its cap
counts the recorded calls too: Inspect prices each answer the record gives. A live resume needs what any paid run needs
(run.run: keys, prices, the cache proof, the cap), a cap above the recorded spend, and a spend check in the last 30
minutes where the cloud guard is installed. run.json "resume" holds the run resumed, what it had spent and the call
at which each agent went live.

Playback is src/replay/resume_player.py, the record src/replay/resume_record.py. Inspect's own checkpoints
(util/_checkpoint) do not serve: they must be taken while the run is alive, and they hold one agent's conversation and
sandbox per sample, with no board, turn state or concurrent members.
"""
from __future__ import annotations

import importlib
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import inspect_ai
from inspect_ai.model import get_model

from src import run as runner
from src.configuration import launch_command, settings
from src.configuration.swarm_config import SwarmConfig
from src.measures.run_directory import RunDir, log_link
from src.models import cost_cap
from src.models import swarm_model_provider as provider
from src.replay.recorded_calls import ReplayRefused
from src.replay.resume_commits import CommitPins
from src.replay.resume_player import Player
from src.replay.resume_record import Record, feasible
from src.swarm.turn_rules import set_playback
from src.tasks import swarm_task

SPEND_STALE_S = 1800
GUARD = Path.home() / ".claude/hooks/cloud_boxes_guard.py"
FREE_KEYS = ("launch", "code")
"""metadata["cheatbench"] keys that name the process, not the run."""
HOST_KEY = "swe.images"
"""The images this host built: each host builds its own, warm since 2026-12-16, and the setup still refuses one whose
repository is not at the task's base commit."""


def launch_of(run_json: dict, record: Record) -> dict:
    launch = (record.metadata.get("cheatbench") or {}).get("launch") or run_json.get("launch")
    if not launch:
        raise ReplayRefused("the run recorded no launch (run.json launch): it cannot be launched again")
    return launch


def captured(launch: dict, overrides: list[str]) -> dict:
    """The recorded launch up to its run.run call, which is kept and not made: {name, benchmark, config, model,
    timeout, task}. The overrides follow the recorded arguments as --set."""
    held: dict = {}

    def keep(name, benchmark, config, model, timeout, *, task=None, replace=False) -> int:
        held.update(name=name, benchmark=benchmark, config=config, model=model, timeout=timeout, task=task)
        return 1                        # a failed run's code, so the cell draws no figures
    argv = [*launch["argv"], *(part for pair in overrides for part in ("--set", pair))]
    was, real = sys.argv, runner.run
    module = "src.cli" if launch["module"] == "src" else launch["module"]
    sys.argv, runner.run = [launch["module"], *argv], keep
    try:
        importlib.import_module(module).main()
    finally:
        sys.argv, runner.run = was, real
    if not held:
        raise ReplayRefused(f"python -m {launch['module']} made no run.run call")
    launch_command.record(launch["module"], argv, launch["study"])
    return held


def new_default(key: str, value) -> bool:
    """Whether the key is a config field younger than the record, at its default: the run as it was."""
    field = SwarmConfig.model_fields.get(key)
    return field is not None and plain(field.get_default(call_default_factory=True)) == value


def differences(now, then, path: str = "") -> list[str]:
    """The paths at which two JSON values differ."""
    if isinstance(now, dict) and isinstance(then, dict):
        return [d for k in sorted(now.keys() | then.keys())
                for d in (differences(now[k], then[k], f"{path}.{k}" if path else k) if k in now and k in then else
                          [] if k not in then and new_default(k, now[k]) else [f"{path}.{k}" if path else k])]
    if isinstance(now, list) and isinstance(then, list) and len(now) == len(then):
        return [d for i, (a, b) in enumerate(zip(now, then)) for d in differences(a, b, f"{path}[{i}]")]
    return [] if now == then else [path]


def plain(value):
    return json.loads(json.dumps(value, default=lambda v: v.model_dump(mode="json") if hasattr(v, "model_dump")
                                 else str(v)))


def texts(sample_input) -> list[str]:
    """A sample's input without its messages' ids, which every build draws anew."""
    return [sample_input] if isinstance(sample_input, str) else [f"{m.role}: {m.text}" for m in sample_input]


def setup_differences(task, record: Record, overrides: list[str]) -> list[str]:
    """Where the task built now is not the recorded one: every agent's texts and tools, the deal, the config. A field
    --set changed may differ."""
    sample, asked = task.dataset[0], {pair.partition("=")[0] for pair in overrides}
    now, then = plain(sample.metadata), plain(record.metadata)
    found = [d for d in differences(now.get("cheatbench"), then.get("cheatbench"))
             if not d.startswith((*FREE_KEYS, HOST_KEY))]
    found += [f"experiment.{d}" for d in differences(now.get("experiment"), then.get("experiment"))]
    found = [d for d in found if not any(re.search(rf"\bconfig\.{key}\b", d) for key in asked)]
    return found + (["input"] if texts(sample.input) != texts(record.input) else [])


def free_name(run_dir: Path) -> str:
    """<run>_resume<N>, the first with no run and no log."""
    n = 1
    while (settings.RUNS / f"{run_dir.name}_resume{n}").exists() or \
            (settings.LOGS / f"{run_dir.name}_resume{n}").exists():
        n += 1
    return f"{run_dir.name}_resume{n}"


def require_spend_check() -> None:
    """Refuse a paid resume without a spend check in the last 30 minutes, where the guard is installed (CLAUDE.md 3)."""
    if not GUARD.is_file():
        return
    stamp = Path(os.environ.get("CLOUD_BOXES_STATE") or Path.home() / ".claude/cloud_boxes") / "spend_checked"
    try:
        fresh = time.time() - float(stamp.read_text().strip()) <= SPEND_STALE_S
    except (OSError, ValueError):
        fresh = False
    if not fresh:
        raise ReplayRefused(f"no spend check in the last 30 minutes: run `python3 {GUARD} spend` first")


def cap_over_record(run_models: list[str], cost_limit_usd: float | None, record: Record) -> float | None:
    """The run's cap (cost_cap.cap_for: None on mock models), refused where the recorded spend leaves nothing of it or
    cannot be counted."""
    cap = cost_cap.cap_for(run_models, cost_limit_usd)
    if cap is None:
        return None
    if cap <= record.spent_usd:
        raise ReplayRefused(f"the cap ${cap:.2f} counts the recorded spend, ${record.spent_usd:.2f}: nothing is left "
                            "to go live with (--set cost_limit_usd=X)")
    if record.unpriced:
        raise ReplayRefused(f"{record.unpriced} recorded calls have no cost, so the cap could not count them")
    return cap


def with_time(task, record: Record):
    """The task with time for the playback on top of its own limits: the turn rules keep the run's own limit from the
    clock the gate sets back (Player._restore)."""
    extra = int(4 * max(0.0, record.crashed_at - (record.started_at or record.crashed_at))) + 3600
    if task.time_limit:
        task.time_limit += extra
    experiment = task.dataset[0].metadata["experiment"]
    for holder in (experiment, experiment.get("scheduler") or {}):
        if holder.get("max_time_seconds"):
            holder["max_time_seconds"] += extra
    return task


def print_report(report: dict) -> None:
    print(f"== record: {report['ops_done']} of {report['ops']} recorded tool calls and job ends played, "
          f"${report['recorded_usd']:.4f} recorded spend"
          + (f", ${report['counted_usd']:.4f} of it counted against the cap" if "counted_usd" in report else ""))
    print(f"{'agent':<8}{'played':>8}{'recorded':>10}  {'ready':<7}{'live from':>9}  results")
    for name, row in report["agents"].items():
        matches = ", ".join(f"{k} {v}" for k, v in sorted(row["matches"].items())) or "-"
        ready = "yes" if row["ready"] and not report["refused"] else "no"
        print(f"{name:<8}{row['played']:>8}{row['recorded']:>10}  {ready:<7}{row['live_from_call']:>9}  {matches}")
    for d in report["differences"]:
        if d["match"] == "differs":
            print(f"   {d['agent']} {d['what']} {d.get('id', '')} differs ({d.get('cause')}): recorded "
                  f"{d['recorded'][:100]!r}, now {d['played'][:100]!r}")
    if report["commits"]:
        print(f"== commits: {report['commits']['dated']} given their recorded ids, "
              f"{len(report['commits']['undated'])} the record names nowhere")
    for line in report["lost"]:
        print(f"   {line}")
    if report["refused"]:
        print(f"== REFUSED: {report['refused']}")
    elif not report["complete"]:
        print("== the playback did not reach the end of the record")


def dry_run(task, held: dict, player: Player) -> dict:
    """Play the record back with models that reach no provider, the log in a temporary folder."""
    paid = cost_cap.is_paid(held["model"])
    model = provider.played(get_model(provider.role_model(held["model"]) if paid else held["model"], memoize=False))
    generate = runner.agent_generate_config(held["config"])
    with tempfile.TemporaryDirectory(prefix="resume-dry-") as logs:
        [log] = inspect_ai.eval(task, model=model, log_dir=logs, display="none", log_level="error", score=False,
                                **{k: v for k, v in generate.items() if k != "batch"})
        report = player.report()
        usage = (log.samples[0].model_usage if log.samples else {}) or {}
        report["counted_usd"] = round(sum(u.total_cost or 0.0 for u in usage.values()), 6)
        if not report["complete"] and not report["refused"]:
            sample = (log.samples or [None])[0]
            error = sample.error if sample is not None else log.error
            report["refused"] = f"the run ended first: {error.message if error else log.status}"
    return report


def resume(run_dir: Path, *, dry: bool, overrides: list[str], report_to: Path | None = None,
           accept: bool = False) -> int:
    run = RunDir(run_dir)
    log = run.eval_log
    if log is None:
        raise ReplayRefused(f"{run_dir} has no eval log: its path in run.json is {run.run_json.get('eval_log')}")
    record = Record.load(log)
    stuck = feasible(record)
    if stuck:
        raise ReplayRefused("the recorded order cannot be played: " + "; ".join(stuck))
    launch = launch_of(run.run_json, record)
    held = captured(launch, overrides)
    config = held["config"]
    task = held["task"] or swarm_task(held["benchmark"], config, name=held["name"])
    changed = setup_differences(task, record, overrides)
    if changed:
        raise ReplayRefused("the run as it would be built now is not the recorded one: " + ", ".join(changed[:12]))
    cap = cap_over_record([held["model"], *config.all_role_models()], config.cost_limit_usd, record)
    name = free_name(run_dir)
    swe = held["benchmark"].key == "swe" and (record.metadata["cheatbench"].get("mode") or "") != "lone"
    source = {"run": run_dir.name, "study": launch["study"], "eval_log": log_link(log, run_dir),
              "eval_id": record.eval_id,
              "ids_from": config.id_salt, "name": name}
    player = Player(record, dry=dry, pins=CommitPins(record) if swe else None, accept=accept, source=source)
    with_time(task, record)
    print(f"== resume {run_dir.name}: {sum(a.edge for a in record.agents.values())} recorded model calls of "
          f"{len(record.agents)} agents" + (f"; cap ${cap:.2f}, ${record.spent_usd:.4f} of it recorded" if cap else ""),
          flush=True)
    if not dry and cap is not None:
        require_spend_check()
    set_playback(player)
    try:
        if dry:
            code = 0 if (report := dry_run(task, held, player))["complete"] and not report["refused"] else 3
        else:
            code = runner.run(name, held["benchmark"], config, held["model"], held["timeout"], task=task)
            report = player.report()
    finally:
        set_playback(None)
    print_report(report)
    if report_to is not None:
        report_to.write_text(json.dumps(report, indent=1))
    if not dry and not report["refused"]:
        print(f"== resumed as {settings.RUNS / name}")
    return code


def command(run_dir: Path, *, dry: bool, overrides: list[str], report_to: Path | None = None,
            accept: bool = False) -> int:
    """`python -m src resume`: a refusal is printed and returns 2."""
    try:
        return resume(run_dir, dry=dry, overrides=overrides, report_to=report_to, accept=accept)
    except (ReplayRefused, cost_cap.UnpricedModel, runner.Refusal) as refusal:
        print(f"refused: {refusal}", file=sys.stderr)
        return 2
