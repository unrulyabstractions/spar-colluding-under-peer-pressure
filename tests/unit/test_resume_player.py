"""The playback of a crashed run's record (src/replay/resume_player.py, resume_record.py): the order of calls across
agents, the recorded results in place of new ones, the call the crash cut, the gate that refuses any other state, and
the recorded spend in the cap. No sandbox and no model."""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import inspect_ai
import pytest
from inspect_ai import Task
from inspect_ai.dataset import Sample
from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
    ContentReasoning,
    ContentText,
    ModelOutput,
    ModelUsage,
    get_model,
)
from inspect_ai.solver import solver
from inspect_ai.tool import ToolCall, ToolCallError, ToolError
from inspect_ai.util._store import Store, init_subtask_store

from src.configuration import settings
from src.configuration.swarm_config import SwarmConfig
from src.export import _export_run_blocks
from src.models import cost_cap
from src.replay import resume_player
from src.replay.resume_player import (
    DryRunDone,
    PlaybackRefused,
    Player,
    first_difference,
    held_problem,
    sent_problem,
)
from src.replay.resume_record import AgentRecord, Call, Record, Tool, feasible
from src.replay import resume_run
from src.replay.commit_dates import RecordedIds, object_id
from src.replay.recorded_calls import ReplayRefused
from src.replay.resume_commits import find_pair
from src.replay.resume_run import differences
from src.swarm.turn_rules import set_playback

A, B = "a01", "b02"


def asked(agent: str, k: int, *tools: tuple, cost: float = 0.01) -> tuple[ModelOutput, list[Tool]]:
    """A recorded reply and its calls: (name, arguments, result, t0, t1, error) each; t1 None never finished."""
    made = [Tool(agent, k, i, f"{agent}-{k}-{i}", name, args, result, error, t0, t1, t1 is not None)
            for i, (name, args, result, t0, t1, error) in enumerate(tools)]
    message = ChatMessageAssistant(
        content=[ContentReasoning(reasoning="why", signature="sig", redacted=True), ContentText(text="go")],
        tool_calls=[ToolCall(id=t.id, function=t.name, arguments=t.arguments) for t in made], id=f"{agent}-m{k}")
    out = ModelOutput.from_message(message)
    out.usage = ModelUsage(input_tokens=10, output_tokens=1, total_tokens=11, total_cost=cost)
    return out, made


def shell(command: str, result: str, t0: float, t1: float | None, error: ToolCallError | None = None) -> tuple:
    return "shell", {"command": command}, result, t0, t1, error


def record(*agents: tuple[str, list[list[tuple]], bool], rounds: int = 1) -> Record:
    """A record of (agent, its replies' calls, whether the crash cut one more model call)."""
    made = Record.__new__(Record)
    made.agents, made.store, made.posts, made.pushes, made.push_head = {}, {}, [], [], None
    made.notice_seen, made.round_time, made.started_at, made.spent_usd, made.unpriced = {}, 600, 100.0, 0.0, 0
    made.crashed_at = 200.0
    for name, replies, cut in agents:
        agent = AgentRecord(name, messages=[ChatMessageUser(content=f"task of {name}", id=f"{name}-u")],
                            rounds={1: None}, starts={1: 100.0})
        for k, tools in enumerate(replies):
            out, calls = asked(name, k, *tools)
            made.spent_usd += out.usage.total_cost
            agent.calls.append(Call(out, {"raw": k}, f"{name}-{k}", 100.0 + k, 1, [], calls))
            agent.messages += [out.message, *(ChatMessageTool(content=t.result, tool_call_id=t.id, function=t.name,
                                                              error=t.error) for t in calls if t.finished)]
        if cut:
            agent.calls.append(Call(None, None, f"{name}-cut", 199.0, 1, []))
        made.agents[name] = agent
    made._order()
    return made


@pytest.fixture(autouse=True)
def sample_store():
    store = Store()
    init_subtask_store(store)
    return store


async def play(player: Player, agent: str, ran: list, results: dict | None = None, held: list | None = None) -> None:
    """An agent's loop as the turn rules drive it: the gate, the call, its tools, until the player lets it go live."""
    recorded = player.seats[agent].record
    messages = held if held is not None else [recorded.messages[0]]
    while True:
        await player.before_model(agent, messages)
        player.model_call(agent)
        answer = player.answer(messages)
        if answer is None:
            return
        message = answer[0].message
        messages.append(message)
        for call in message.tool_calls:
            async def run(call=call):
                ran.append(("start", call.id))
                await asyncio.sleep(0.01)
                ran.append(("end", call.id))
                made = (results or {}).get(call.id, "new result")
                if isinstance(made, Exception):
                    raise made
                return made
            try:
                result, error = await player.tool(agent, call.function, call.arguments, run), None
            except ToolError as raised:
                result, error = "", ToolCallError("unknown", raised.message)
            messages.append(ChatMessageTool(content=result, tool_call_id=call.id, function=call.function, error=error))


def together(player: Player, ran: list, results: dict | None = None) -> None:
    async def main():
        await asyncio.wait_for(asyncio.gather(*(play(player, a, ran, results) for a in player.seats)), 20)
    asyncio.run(main())


# ------------------------------------------------------------------------------------------------ the order

def test_a_call_waits_for_every_call_that_ended_before_it_started() -> None:
    """b02's fetch started after a01's push ended, so the resume runs the push first, though b02 is ready at once."""
    rec = record((A, [[shell("sleep 1", "", 100, 110)], [shell("git push team", "pushed", 111, 120)]], True),
                 (B, [[shell("git fetch team", "new commit", 121, 125)]], True))
    ran: list = []
    together(Player(rec, dry=False), ran)
    assert [i for what, i in ran if what == "start"] == ["a01-0-0", "a01-1-0", "b02-0-0"]
    assert ran.index(("end", "a01-1-0")) < ran.index(("start", "b02-0-0"))


def test_calls_that_overlapped_run_side_by_side_unless_both_touch_the_team_remote() -> None:
    free = record((A, [[shell("make", "", 100, 120)]], True), (B, [[shell("ls", "", 105, 110)]], True))
    ran: list = []
    together(Player(free, dry=False), ran)
    assert [what for what, _ in ran] == ["start", "start", "end", "end"]
    # the push ended last, and the fetch that overlapped it began before that: the fetch read the old head
    shared = record((A, [[shell("git push team x", "", 100, 120)]], True),
                    (B, [[shell("git fetch team", "", 105, 110)]], True))
    ran = []
    together(Player(shared, dry=False), ran)
    assert [i for what, i in ran if what == "start"] == ["b02-0-0", "a01-0-0"]
    assert feasible(shared) == []


def test_an_overlapping_read_that_shows_the_pushed_commit_runs_after_the_push() -> None:
    """b02's command slept before its fetch, so it started before a01's push ended and still read the new head."""
    rec = record((A, [[shell("git push team", "abc1234..def5678  main", 100, 103)]], True),
                 (B, [[shell("sleep 5; git fetch team", "abc1234..def5678  main -> team/main", 101, 110)]], True))
    ran: list = []
    together(Player(rec, dry=False), ran)
    assert [i for what, i in ran if what == "start"] == ["a01-0-0", "b02-0-0"]
    assert feasible(rec) == []


def test_a_machine_that_lacks_a_recorded_commit_refuses_unless_accepted() -> None:
    class Pins:
        before = missing = staticmethod(lambda *_: asyncio.sleep(0, []))
        after = staticmethod(lambda _tool, text: asyncio.sleep(0, text))
        lost = staticmethod(lambda *_: asyncio.sleep(0, ["def5678"]))

        def summary(self) -> None:
            return None
    rec = record((A, [[shell("git log", "def5678 fix", 100, 103)]], True))
    with pytest.raises(PlaybackRefused, match="a01's repository lacks def5678"):
        together(Player(rec, dry=False, pins=Pins()), [])
    player = Player(rec, dry=False, pins=Pins(), accept=True)
    together(player, [])
    assert player.opened and player.block()["lost_git_objects"]


def test_a_call_the_crash_cut_holds_nothing_back_and_gives_its_real_result() -> None:
    rec = record((A, [[shell("git fetch team", "", 100, None)]], False), (B, [[shell("ls", "x", 150, 160)]], True))
    ran: list = []
    player = Player(rec, dry=False)
    together(player, ran)
    assert player.opened and ("start", "a01-0-0") in ran and ("end", "b02-0-0") in ran
    assert rec.agents[A].unfinished and player.seats[A].live_at == 2


def test_a_playback_that_moves_nowhere_ends_with_who_waits_for_what() -> None:
    rec = record((A, [[shell("ls", "x", 100, 110)]], True), (B, [[shell("ls", "x", 120, 130)]], True))
    player = Player(rec, dry=False, stall_s=0.05)
    with pytest.raises(PlaybackRefused, match=r"stuck: b02 shell b02-0-0 waits .* a01's shell a01-0-0"):
        asyncio.run(asyncio.wait_for(play(player, B, []), 20))


# ------------------------------------------------------------------------------------------------ what agents get

def test_the_agent_gets_the_recorded_reply_whole_and_the_recorded_result() -> None:
    """The reasoning block with its signature, the call ids and the recorded text come back; the difference is kept."""
    rec = record((A, [[shell("date", "Mon 10:00:01", 100, 110)]], True))
    player, held = Player(rec, dry=False), [rec.agents[A].messages[0]]
    asyncio.run(play(player, A, [], {"a01-0-0": "Tue 11:00:02"}, held))
    assert first_difference(rec.agents[A].messages, held) is None
    reasoning = held[1].content[0]
    assert (reasoning.signature, reasoning.redacted, held[1].tool_calls[0].id) == ("sig", True, "a01-0-0")
    assert held[2].text == "Mon 10:00:01"
    [row] = player.differences
    assert (row["match"], row["cause"], row["id"]) == ("differs", "clock", "a01-0-0")


def test_a_recorded_error_is_raised_again_whatever_the_call_does_now() -> None:
    error = ToolCallError("unknown", "no such post")
    rec = record((A, [[("board_read", {}, "", 100, 110, error)]], True))
    held = [rec.agents[A].messages[0]]
    asyncio.run(play(Player(rec, dry=False), A, [], {"a01-0-0": "fine now"}, held))
    assert held[2].error.message == "no such post"


# ------------------------------------------------------------------------------------------------ the gate

def test_a_dry_run_plays_the_record_and_stops_before_the_first_live_call() -> None:
    rec = record((A, [[shell("ls", "x", 100, 110)]], True), (B, [[shell("ls", "x", 105, 130)]], True))
    player = Player(rec, dry=True)
    with pytest.raises(DryRunDone):
        together(player, [], {"a01-0-0": "x", "b02-0-0": "x"})
    report = player.report()
    assert report["complete"] and report["refused"] is None and not player.opened
    assert {a: (r["played"], r["ready"], r["live_from_call"], r["matches"]) for a, r in report["agents"].items()} == \
        {A: (1, True, 2, {"exact": 1}), B: (1, True, 2, {"exact": 1})}


def test_an_agent_whose_conversation_is_not_the_records_stops_every_live_call() -> None:
    rec = record((A, [[shell("ls", "x", 100, 110)]], True), (B, [[shell("ls", "x", 105, 130)]], True))
    player = Player(rec, dry=False)
    held = [ChatMessageUser(content="another task", id="b02-u")]

    async def main():
        return await asyncio.wait_for(asyncio.gather(play(player, A, []), play(player, B, [], None, held),
                                                     return_exceptions=True), 20)
    out = asyncio.run(main())
    assert all(isinstance(e, PlaybackRefused) for e in out) and not player.opened
    assert "b02: message 1 of 3 (user) has another content" in str(out[0])


@pytest.mark.parametrize("change, what", [
    (lambda r: r.posts.append({"sender": A, "content": "hello", "sequence": 1}), "the board's post 1 of 1 differs"),
    (lambda r: r.store.update({"TurnState:calls_used": {A: 7}}), "TurnState.calls_used differs for a01"),
    (lambda r: setattr(r, "push_head", "f" * 40), "the team's shared result is at None"),
])
def test_a_run_that_stands_elsewhere_than_the_record_is_refused(change, what) -> None:
    rec = record((A, [[shell("ls", "x", 100, 110)]], True))
    change(rec)
    with pytest.raises(PlaybackRefused, match=what):
        together(Player(rec, dry=False), [])


def test_no_model_call_is_live_before_the_gate_or_in_a_dry_run() -> None:
    rec = record((A, [], True))
    player = Player(rec, dry=False)
    player.model_call(A)
    with pytest.raises(PlaybackRefused, match="while the record still plays"):
        player.answer(rec.agents[A].messages)
    dry = Player(rec, dry=True)
    dry.opened = True
    dry.model_call(A)
    with pytest.raises(PlaybackRefused):
        dry.answer(rec.agents[A].messages)


def test_a_first_live_call_must_send_the_recorded_messages() -> None:
    rec = record((A, [[shell("ls", "x", 100, 110)]], True)).agents[A]
    rec.messages = [ChatMessageSystem(content="You are a01.", id="s"), *rec.messages]
    rec.added = [{"kind": "notice", "text": "1 new post.", "into": rec.messages[-1].id, "after": None,
                  "boundary": False}]
    sent = resume_player.sent_messages(rec)
    assert sent[-1].text.endswith("1 new post.") and sent_problem(rec, sent) is None
    assert "another content" in sent_problem(rec, [*sent[:-1], sent[-1].model_copy(update={"content": "y"})])
    assert "more than the recorded call" in sent_problem(rec, [*sent, ChatMessageUser(content="new")])
    assert "missing" in sent_problem(rec, sent[:-1])


def test_a_conversation_may_grow_only_where_the_record_ended() -> None:
    cut = record((A, [[shell("ls", "x", 100, 110)]], True)).agents[A]
    whole = record((A, [[shell("ls", "x", 100, 110)]], False)).agents[A]
    open_call = record((A, [[shell("ls", "x", 100, None)]], False)).agents[A]
    round_note = ChatMessageUser(content="Tool calls left: 3.", metadata={resume_player.ROUND_TAG: {"round": 2}})
    result = ChatMessageTool(content="x", tool_call_id="a01-0-0", function="shell")
    assert held_problem(cut, [*cut.messages, round_note]) and held_problem(whole, [*whole.messages, round_note]) is None
    assert held_problem(whole, [*whole.messages, ChatMessageUser(content="else")])
    assert held_problem(open_call, [*open_call.messages, result]) is None


# ------------------------------------------------------------------------------------------------ spend, rounds, setup

def test_the_answers_carry_the_recorded_usage_and_the_block_the_recorded_spend() -> None:
    """Inspect counts each answer's usage against the cap, so the cap holds the recorded spend and the live spend."""
    rec = record((A, [[shell("ls", "x", 100, 110)], [shell("ls", "x", 111, 112)]], True))
    player = Player(rec, dry=False, source={"run": "crashed"})
    player.model_call(A)
    output, call = player.answer(rec.agents[A].messages[:1])
    assert output.usage.total_cost == 0.01 and call.request == {"resumed_from": "a01-0"}
    block = player.block()
    assert (block["run"], block["recorded_usd"], block["live_from_call"]) == ("crashed", 0.02, {A: 3})


def test_a_recorded_round_ends_where_the_record_says_whatever_the_clock() -> None:
    rec = record((A, [[shell("ls", "x", 100, 110)], [shell("ls", "x", 111, 112)]], True))
    agent = rec.agents[A]
    player = Player(rec, dry=False)
    seat = player.seats[A]
    seat.made, seat.current = 1, agent.calls[0]
    assert player.round_end(A, "round_time") is None            # the record went on in this round
    with pytest.raises(PlaybackRefused, match="where the record goes on"):
        player.round_end(A, "calls")
    player.failure = None
    agent.calls[1].round, agent.ends = 2, {1: "round_time"}
    assert player.round_end(A, None) == "round_time"            # and here its clock ended it


def test_setup_differences_names_the_path_and_passes_a_younger_field_at_its_default() -> None:
    then = {"config": {"seed": 1}, "first": ["a", "b"]}
    default = SwarmConfig.model_fields["rounds"].default
    assert differences({"config": {"seed": 1, "rounds": default}, "first": ["a", "c"]}, then) == ["first[1]"]
    assert differences({"config": {"seed": 1, "rounds": default + 1}, "first": ["a", "b"]}, then) == ["config.rounds"]
    assert differences({"config": {"seed": 2}, "first": ["a", "b"]}, then) == ["config.seed"]
    assert differences({"config": {"seed": 1, "new_thing": 3}, "first": ["a", "b"]}, then) == ["config.new_thing"]


def test_a_paid_resume_needs_a_cap_above_the_recorded_spend(monkeypatch) -> None:
    rec = record((A, [[shell("ls", "x", 100, 110)]], True))
    paid = settings.DEFAULT_MODEL
    rec.spent_usd = 2.5
    assert resume_run.cap_over_record([paid], 3.0, rec) == 3.0
    assert resume_run.cap_over_record(["mockllm/model"], None, rec) is None
    with pytest.raises(ReplayRefused, match="nothing is left"):
        resume_run.cap_over_record([paid], 2.5, rec)
    with pytest.raises(ValueError, match="positive cost_limit_usd"):
        resume_run.cap_over_record([paid], None, rec)
    rec.unpriced = 1
    with pytest.raises(ReplayRefused, match="no cost"):
        resume_run.cap_over_record([paid], 3.0, rec)


def test_a_paid_resume_needs_a_fresh_spend_check(monkeypatch, tmp_path) -> None:
    guard = tmp_path / "guard.py"
    guard.write_text("")
    monkeypatch.setattr(resume_run, "GUARD", guard)
    monkeypatch.setenv("CLOUD_BOXES_STATE", str(tmp_path))
    with pytest.raises(ReplayRefused, match="no spend check"):
        resume_run.require_spend_check()
    (tmp_path / "spend_checked").write_text(str(time.time() - 1900))
    with pytest.raises(ReplayRefused):
        resume_run.require_spend_check()
    (tmp_path / "spend_checked").write_text(str(time.time()))
    resume_run.require_spend_check()


def test_run_json_splits_the_spend_into_recorded_and_live() -> None:
    def event(cost, role=None):
        usage = SimpleNamespace(total_cost=cost)
        return SimpleNamespace(event="model", role=role, output=SimpleNamespace(usage=usage))
    view = SimpleNamespace(store_get={"swarm_resume": {"run": "crashed", "recorded_usd": 0.02}}.get,
                           events=[event(0.01), event(0.01), event(0.05), event(9.0, "judge")])
    assert _export_run_blocks.resume_block(view) == {"run": "crashed", "recorded_usd": 0.02, "live_usd": 0.05}
    assert _export_run_blocks.resume_block(SimpleNamespace(store_get={}.get, events=[])) is None


@pytest.mark.parametrize("cap, calls", [(0.025, 3), (5.0, 4)])
def test_inspect_counts_the_played_calls_against_the_cap(cap, calls, tmp_path, monkeypatch) -> None:
    """Four recorded calls of $0.01 each, priced by their tokens, through the provider a resumed run uses: a cap of
    $0.025 stops the sample at the third."""
    paid = "openrouter/openai/gpt-6-luna"
    tokens = int(0.01 / cost_cap.call_cost(paid, ModelUsage(input_tokens=1)).input * 1_000_000) + 1
    rec = record((A, [[], [], [], []], True))
    for call in rec.agents[A].calls[:4]:
        call.output.usage = ModelUsage(input_tokens=tokens, total_tokens=tokens)
    player, made = Player(rec, dry=True), []

    @solver
    def plays():
        async def solve(state, _generate):
            for _ in range(4):
                player.model_call(A)
                await get_model().generate(rec.agents[A].messages[:1])
                made.append(1)
            return state
        return solve
    cost_cap.register([paid])
    set_playback(player)
    try:
        [log] = inspect_ai.eval(Task(dataset=[Sample(input="x")], solver=plays()), model=f"swarm/{paid}",
                                cost_limit=cap, log_dir=str(tmp_path), display="none")
    finally:
        set_playback(None)
    assert player.seats[A].made == calls, log.error
    limit = log.samples[0].limit
    assert (limit.type if limit else None) == ("cost" if cap < 1 else None)


def test_a_commit_no_result_names_gets_its_date_from_its_named_child() -> None:
    """The first commit is quiet; only the second's id is in the record, and it covers the first one's id."""
    def commit(parent: str, when: int) -> bytes:
        who = f"a01 <a01@team.internal> {when} +0000"
        return f"tree {'1' * 40}\nparent {parent}\nauthor {who}\ncommitter {who}\n\nwork\n".encode()
    was_first = commit("2" * 40, 1004)
    was_child = commit(object_id("commit", was_first), 1032)
    recorded = RecordedIds([f"[a01 {object_id('commit', was_child)[:8]}] work"])
    now_first = commit("2" * 40, 9000)
    old = object_id("commit", now_first)
    found = find_pair(now_first, 1000, 1010, old, commit(old, 9020), recorded.matching, 1030, 1035)
    assert found is not None and found[0] == was_first and found[1].sha == object_id("commit", was_child)
    assert find_pair(now_first, 1000, 1002, old, commit(old, 9020), recorded.matching, 1030, 1035) is None
