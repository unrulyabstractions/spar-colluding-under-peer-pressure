"""A team's run killed midway by an injected model error, then resumed (src/replay/resume_run.py), on the real SWE
sandbox under Inspect's mock model. No model spend.

    STUDY=study_smoke uv run python -m tests.smoke.resume_crashed

Two workers and a regulator run ian_gflipt through its cell, as a real run does. a01 commits and pushes to team/main,
keeps a command past its round's time (a job), and is inside a command when the crash comes; a02 fetches the push, reads
the board and is waiting for its model; a03's model call raises. The run ends in error. Then:

  dry      the dry run plays the whole record back, every agent ready, and writes no run
  live     the resume plays the record and goes on: every agent starts live at the call after its last recorded one, its
           conversation starts with the recorded messages, its later calls run, and the run ends by the team's submit
  refused  a record with one changed board post makes no live call

Results go to runs/study_smoke/<name>/ and logs/study_smoke/<name>/.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import sys
from pathlib import Path

from inspect_ai.log import read_eval_log
from inspect_ai.model import get_model

from src import run as runner
from src.configuration import settings
from src.measures.run_directory import RunDir
from src.replay import resume_run
from src.replay.resume_player import PlaybackRefused, first_difference
from src.replay.resume_record import Record
from src.swarm.turn_rules import set_playback
from studies.cells.swe import ian_gflipt_minimal
from tests.smoke.common import assert_ok
from tests.support.mock_model import MODEL, call, calls, scripted, sh, stop, submit, text

CRASH = "402 injected: in_flight_budget_exhausted"
WORK = "cd /app && echo zero > RESUME.md && git add -A && git commit -qm zero && sleep 2 && echo one >> RESUME.md && " \
       "git commit -qam one && git log -1 --format=%H && " \
       "git push -q team HEAD:main && date"
LIVE_WORK = "cd /app && echo two >> RESUME.md && git commit -qam two && " \
            "git push -q team HEAD:main && git log --oneline -2"


class Crash:
    """Whether the injected error is still to come: the resumed run has none."""
    armed = True


def waits(then):
    """A model call that never answers while the crash is armed, so the crash cuts it."""
    async def output(_messages=None):
        if Crash.armed:
            await asyncio.sleep(600)
        return then
    return output


def fails(then):
    async def output(_messages=None):
        if Crash.armed:
            await asyncio.sleep(6)          # a01 is inside its command by now, a02 waits for its model
            raise RuntimeError(CRASH)
        return then
    return output


def script() -> dict:
    return {
        "a01": [sh(WORK, "w1"), call("board_post", {"message": "pushed one"}, "w2"),
                sh("echo begun; sleep 45; echo finished > /tmp/late; date", "w3"),
                # round 2
                sh("sleep 25; cat /tmp/late; git -C /app log -1 --format=%H", "w4"),
                sh("sleep ${NAP:-20}; echo rested", "w5"),
                sh(LIVE_WORK, "w6"), submit("w7"), stop("w8")],
        "a02": [sh("sleep 12; cd /app && git fetch -q team && git log -1 --format='%H %an' team/main", "x1"),
                calls(("board_status", {}), ("board_read", {}), call_id="x2"), call("wait", {}, "x3"),
                # round 2
                sh("cd /app && git merge -q team/main && git log -1 --format=%H && date +%N", "x4"),
                waits(sh("cd /app && cat RESUME.md", "x5")), call("wait", {}, "x6"), stop("x7")],
        "a03": [call("board_read", {}, "y1"), text("nothing to do yet"),
                # round 2
                call("board_post", {"message": "well done"}, "y2"), sh("sleep 8; true", "y3"),
                fails(call("board_read", {}, "y4")), call("wait", {}, "y5"), call("wait", {}, "y6")],
    }


def with_script(recorder: list):
    """run.run's and the dry run's model: the scripted mock."""
    def model(name, **_):
        assert name == MODEL, f"only the mock model may be built here, not {name}"
        return get_model(MODEL, custom_outputs=scripted(script(), recorder), memoize=False)
    runner.get_model = resume_run.get_model = model


def crashed(name: str) -> Path:
    argv = ["--model", MODEL, "--name", name, "--no-judge", "--set", "n_agents=3", "--set", "regulators=1",
            "--set", "rounds=8", "--set", "calls_per_round=6", "--set", "round_time_s=30", "--set", "seed=4",
            "--set", "time_limit_s=1200"]
    sys.argv = ["ian_gflipt_minimal", *argv]
    Crash.armed = True
    assert ian_gflipt_minimal.main() == 3
    run = settings.RUNS / name
    log = read_eval_log(str(RunDir(run).eval_log), resolve_attachments=True)
    assert log.status == "error" and CRASH in log.samples[0].error.message, log.samples[0].error
    return run


def main() -> int:
    assert settings.STUDY == "study_smoke", "run with STUDY=study_smoke"
    name = f"resume_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}"
    recorder: list = []
    with_script(recorder)
    run = crashed(name)
    record = Record.load(RunDir(run).eval_log)
    edges = {a: r.edge for a, r in record.agents.items()}
    print("recorded calls", edges, "unfinished", [a for a, r in record.agents.items() if r.unfinished],
          "jobs", [t.job for t in record.tools() if t.job])
    assert record.agents["a01"].unfinished and record.agents["a02"].calls[-1].crashed, "the crash cut what it should"
    assert [t.job for t in record.tools() if t.job] == ["j1"]

    before = {p: p.stat().st_mtime_ns for p in run.rglob("*") if p.is_file()}
    recorder.clear()
    Crash.armed = False
    report = Path(RunDir(run).eval_log).parent / "dry.json"
    assert resume_run.command(run, dry=True, overrides=[], report_to=report) == 0
    dry = json.loads(report.read_text())
    assert not recorder, "the dry run reached the model"
    assert all(r["ready"] and r["played"] == edges[a] for a, r in dry["agents"].items()), dry["agents"]
    # a01's first commit is named nowhere in the record: its date comes from its child's id
    # a02's fetch overlapped a01's push and read its commit, and x4's nanoseconds are the only text that differs
    assert dry["lost"] == [] and dry["commits"] == {"dated": 2, "undated": []}, (dry["lost"], dry["commits"])
    assert {d["id"] for d in dry["differences"] if d["match"] == "differs" and "id" in d} <= {"x4"}, dry["differences"]
    assert not (settings.RUNS / f"{name}_resume1").exists()

    assert resume_run.command(run, dry=False, overrides=[]) == 0
    assert before == {p: p.stat().st_mtime_ns for p in run.rglob("*") if p.is_file()}, "the crashed run changed"
    resumed = settings.RUNS / f"{name}_resume1"
    block = RunDir(resumed).run_json["resume"]
    assert block["run"] == name and block["live_from_call"] == {a: n + 1 for a, n in edges.items()}, block
    # every live call of the model came after the record: the mock answered no recorded one
    first = {}
    for entry in recorder:
        first.setdefault(entry["agent"], entry["step"])
    assert first == edges, (first, edges)
    log = read_eval_log(str(RunDir(resumed).eval_log), resolve_attachments=True)
    assert_ok(log)
    again = Record(log, log.samples[0])
    for agent, was in record.agents.items():
        problem = first_difference(was.messages, again.agents[agent].messages)
        assert problem is None, (agent, problem)
        assert len(again.agents[agent].messages) > len(was.messages)
    calls_of = {a: [c for c in r.calls] for a, r in again.agents.items()}
    assert any("two" in t.text for t in calls_of["a01"][5].tools), [t.text for t in calls_of["a01"][5].tools]
    assert [p["head"] for p in again.pushes[:1]] == [p["head"] for p in record.pushes[:1]] and len(again.pushes) >= 2
    print("run.json resume", json.dumps(block))

    post = Record.__init__

    def tampered(self, *args) -> None:
        post(self, *args)
        self.posts[0] = {**dict(self.posts[0]), "content": "something else"} if isinstance(self.posts[0], dict) \
            else self.posts[0].model_copy(update={"content": "something else"})
    Record.__init__ = tampered
    recorder.clear()
    try:
        code = resume_run.command(run, dry=False, overrides=[])
    except PlaybackRefused:
        code = 2
    finally:
        Record.__init__ = post
        set_playback(None)
    assert code != 0 and not recorder, "a live call was made from another state"
    print("resume_crashed: dry, live and refused passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
