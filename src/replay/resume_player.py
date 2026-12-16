"""The player of a resumed run: it answers each agent's recorded model calls, runs their tools for real in the record's
order, gives each agent its recorded results, and holds every agent at the end of its record until the whole record is
played and checked. Then the run goes on live.

    player = Player(Record.load(log), dry=False, pins=CommitPins(...))
    set_playback(player)            # src/swarm/turn_rules: the turn rules, command jobs and model provider ask it
    inspect_ai.eval(task, ...)
    player.report()

What it decides, hook by hook (src/swarm/turn_rules/_turn_playback.py):

    before_model    an agent whose next call is in the record goes on; one at the end of its record waits (the gate)
    model_call      the notices the filter added to this call in the record, in place of new ones
    answer          the recorded output, its usage included, so Inspect's cost cap counts it; None for a live call,
                    after the messages about to be sent were compared with the record
    tool            waits until every call that ended before this one started in the record is done, runs it,
                    gives its commits their recorded ids, compares the output and returns the recorded one
    command         how long a command call waits, and the job it became
    round_message   the recorded round message
    round_end       where the record ended the round, whatever the clock says now

The gate opens once, when every recorded call is done and every agent has reached the end of its record: at a live model
call, in a tool call the crash cut, or with its round over. `_open` then checks every agent's conversation against the
record, the board's posts, the calls each agent has used, the pushes the harness saw and the git objects the recorded
results name. Any problem refuses the whole
resume (PlaybackRefused) before a live call is made. A dry run stops there (DryRunDone). Else the clocks are set back to
where the crash left them, so a round under way keeps the time it had left, and every agent goes live.

A call the record never saw finish orders nothing and is not waited for; its own agent goes live after it. Nothing here
waits forever: with no call running and none finishing for STALL_S the run ends with who waits for what.
"""
from __future__ import annotations

import asyncio
import time
from collections import Counter
from contextvars import ContextVar
from dataclasses import dataclass, field

from inspect_ai.log import transcript
from inspect_ai.model import ChatMessageUser, ModelCall
from inspect_ai.tool import ToolError
from inspect_ai.util import LimitExceededError, store, store_as

from src.replay.output_match import cause_of, match_of
from src.replay.resume_record import AgentRecord, Call, Job, Record, Tool
from src.swarm.turn_rules import (
    NOTICE_TAG,
    ROUND_TAG,
    Refused,
    TurnState,
    is_record,
    live_record,
    provider_system_text,
)
from src.swarm.turn_rules._turn_pushes import Pushes
from src.swarm.turn_rules._turn_rules_filter import with_paragraph

RESUME_TAG = "swarm_resume"
"""Info events of a resume, and its sample store key: where the run went live, the recorded spend, the differences."""
STALL_S = 180.0
"""With no call running and none done for this long, the playback is stuck."""
OVERRUN_S = 300.0
"""How much longer than in the record, at least, a played command may run before it is kept as a job."""
TELL_S = 30.0
"""Seconds between two lines on how far the playback is."""
CLOCK_ENDS = (None, "time", "round_time")
SHOWN = 400


class PlaybackRefused(RuntimeError):
    """The resumed run does not stand where the record left it: no live call is made."""


class DryRunDone(Exception):
    """The whole record is played and a dry run stops here."""


@dataclass(frozen=True)
class Planned:
    """How a played command call runs: how long it waits, and the job it became in the record."""
    wait: float
    job: str | None


@dataclass
class Seat:
    """Where one agent stands: the model calls it has made, the reply whose tools run now, the tool calls of it already
    claimed, and the messages it holds at the gate."""
    record: AgentRecord
    made: int = 0
    current: Call | None = None
    claimed: set[int] = field(default_factory=set)
    at_edge: bool = False
    checked: bool = False
    held: list | None = None
    live_at: int | None = None

    @property
    def next(self) -> Call | None:
        return self.record.calls[self.made] if self.made < len(self.record.calls) else None


CALL: ContextVar[tuple[str, Call | None] | None] = ContextVar("resume_call", default=None)
"""The agent and the recorded call of the model call under way: model_call sets it, answer reads it."""
TOOL: ContextVar[Tool | None] = ContextVar("resume_tool", default=None)
"""The recorded tool call under way."""


class Player:
    def __init__(self, record: Record, *, dry: bool, pins=None, accept: bool = False, source: dict | None = None,
                 stall_s: float = STALL_S) -> None:
        self.record, self.dry, self.pins, self.stall_s = record, dry, pins, stall_s
        self.source, self.accept = source or {}, accept     # accept: go live though git objects differ (lost)
        self.seats = {name: Seat(agent, at_edge=not agent.calls) for name, agent in record.agents.items()}
        self.done = [False] * len(record.ops)
        self.low = 0                    # every op before this one is done
        self.opened = False
        self.failure: BaseException | None = None
        self.running: dict[int, str] = {}
        self.jobs: dict[str, float] = {}        # each job of the record that runs again -> when its call returned
        self.waiting: dict[str, str] = {}
        self.tasks: list[asyncio.Task] = []     # the ends of jobs under way, kept so that none is collected
        self.moved = self.told = time.monotonic()
        self.changed: asyncio.Condition | None = None
        self.matches: dict[str, Counter] = {name: Counter() for name in self.seats}
        self.differences: list[dict] = []
        self.lost: list[str] = []               # git objects the record shows and the machines lack

    # ---------------------------------------------------------------- waiting
    async def _wait(self, who: str, what: str, ready) -> None:
        """Wait until ready() holds or the playback failed. One that moves nowhere for stall_s is stuck."""
        self.changed = self.changed or asyncio.Condition()
        self.waiting[who] = what
        try:
            async with self.changed:
                while not ready():
                    self._raise()
                    try:
                        await asyncio.wait_for(self.changed.wait(), min(self.stall_s, 5.0))
                    except (TimeoutError, asyncio.TimeoutError):
                        if not self._busy() and time.monotonic() - self.moved > self.stall_s:
                            self._fail(PlaybackRefused("the playback is stuck: " + self._stuck()))
            self._raise()
        finally:
            self.waiting.pop(who, None)

    def _busy(self) -> bool:
        """Whether a recorded call runs, or a job whose maker is done has not run well past its recorded time."""
        if self.running:
            return True
        now = time.monotonic()
        return any(not self.done[op.end] and op.id in self.jobs
                   and now - self.jobs[op.id] < max(4 * (op.t1 - op.t0), op.t1 - op.t0 + OVERRUN_S)
                   for op in self.record.ops if isinstance(op, Job))

    def _stuck(self) -> str:
        waits = "; ".join(f"{w} waits for {what}" for w, what in sorted(self.waiting.items()))
        first = self.record.ops[self.low] if self.low < len(self.record.ops) else None
        return f"{waits}. The first call not done: {described(first)}"

    def _raise(self) -> None:
        if self.failure is not None:
            raise type(self.failure)(*self.failure.args)

    def _fail(self, failure: BaseException) -> None:
        self.failure = self.failure or failure
        self._raise()

    async def _notify(self) -> None:
        """Something moved: open the gate when that was the last of the record, and wake who waits."""
        self.moved = time.monotonic()
        if not self.opened and self.moved - self.told >= TELL_S:
            self.told = self.moved
            print(f"== playback: {sum(self.done)} of {len(self.done)} tool calls and job ends done", flush=True)
        try:
            if not self.opened and self.failure is None and self.low == len(self.done) \
                    and all(seat.at_edge for seat in self.seats.values()):
                await self._open()
        finally:
            self.changed = self.changed or asyncio.Condition()
            async with self.changed:
                self.changed.notify_all()

    def _finish(self, end: int | None) -> None:
        if end is None:
            return
        self.done[end] = True
        while self.low < len(self.done) and self.done[self.low]:
            self.low += 1

    # ---------------------------------------------------------------- the model's calls
    async def before_model(self, agent: str, messages: list) -> None:
        """Before the agent's next model call: go on when the record answers it, else wait at the gate."""
        seat = self.seats[agent]
        if self.opened:
            return
        self._raise()
        if seat.next is not None and not seat.next.crashed:
            return
        seat.held, seat.at_edge = list(messages), True
        await self._notify()
        await self._wait(agent, "the end of the record", lambda: self.opened)

    def model_call(self, agent: str) -> list[tuple[str, str]] | None:
        """The model filter asks at each call: the texts it added in the record, or None for a call the record lacks
        (or cut before the filter ran), which gets new ones."""
        seat = self.seats[agent]
        call = seat.next
        CALL.set((agent, call))
        return None if call is None or (call.crashed and not call.added) else call.added

    def answer(self, messages: list):
        """The model provider asks with the messages about to be sent: the recorded answer, or None for a live call,
        which is refused before the gate opened, in a dry run, and where its messages are not the record's."""
        held = CALL.get()
        if held is None:
            if self.dry:
                raise PlaybackRefused("a dry run makes no model call")
            return None
        agent, call = held
        seat = self.seats[agent]
        if call is not None and not call.crashed and seat.next is call:
            seat.made, seat.current, seat.claimed = seat.made + 1, call, set()
            output = call.output.model_copy(deep=True)
            return output, ModelCall.create({"resumed_from": call.uuid}, call.response)
        if not self.opened or self.dry:
            raise PlaybackRefused(f"{agent} asked for a live model call while the record still plays")
        if not seat.checked:
            problem = sent_problem(seat.record, messages)
            if problem:
                self._fail(PlaybackRefused(f"{agent}'s first live call is not the record's: {problem}"))
            seat.checked = True
        seat.current = None
        if seat.live_at is None:
            seat.live_at = seat.record.edge + 1
        return None

    # ---------------------------------------------------------------- the rounds
    def round_message(self, agent: str, number: int | None, made):
        """The recorded message of a recorded round, with the parts' records of the new one; the new one otherwise."""
        rounds = self.seats[agent].record.rounds
        if number not in rounds or self.opened:
            return made
        recorded = rounds[number]
        if recorded is None:
            if made is not None:
                self._differs(agent, "round message", "", made[0].text, "")
            return None
        if made is None or made[0].text != recorded.text:
            self._differs(agent, "round message", recorded.text, made[0].text if made else "", "")
        message = recorded.model_copy(deep=True)
        notice = (message.metadata or {}).get(NOTICE_TAG)
        if notice and notice.get("seen"):
            notice["seen"] = self._sequence(notice["seen"])
        return message, list(made[1]) if made else []

    def round_end(self, agent: str, reason: str | None) -> str | None:
        """Why the agent's round ends at this boundary: the new run's reason, its clock's replaced by the record's."""
        seat = self.seats[agent]
        call = seat.current
        if call is None or self.opened and seat.made >= len(seat.record.calls):
            return reason
        follows = seat.next
        record = seat.record
        if follows is not None and follows.round == call.round:
            expected = None
        elif follows is not None or call.round in record.ends:
            expected = record.ends.get(call.round) or "round_time"
        else:                                   # the round under way at the crash
            if reason not in CLOCK_ENDS:
                return reason
            limit, start = self.record.round_time, record.starts.get(call.round)
            last = self.record.crashed_at if record.unfinished else \
                max((t.t1 for t in call.tools if t.t1), default=call.t0)
            return "round_time" if limit and start and last - start >= limit else None
        if reason in CLOCK_ENDS:
            return expected
        if expected is None:
            self._fail(PlaybackRefused(f"{agent}'s round {call.round} ends ({reason}) where the record goes on"))
        return reason

    async def after_boundary(self, agent: str, messages: list, over: bool) -> bool:
        """After a batch and the round's decision: the agent's next model call waits here, or its round is over."""
        if self.opened:
            return over
        self._raise()
        if not over:
            await self.before_model(agent, messages)
            return False
        return True

    async def round_over(self, agent: str) -> None:
        """After an agent's round and its record (turn_activation.after_activation): an agent with no call left in the
        record makes none until the others are done, so it stands at the gate."""
        seat = self.seats[agent]
        if not self.opened and seat.next is None:
            seat.at_edge = True
        await self._notify()

    # ---------------------------------------------------------------- the tools
    def _claim(self, seat: Seat, name: str, arguments: dict) -> Tool | None:
        call = seat.current
        left = [t for t in call.tools if t.index not in seat.claimed and t.ran and t.name == name] if call else []
        tool = next((t for t in left if t.arguments == arguments), left[0] if left else None)
        if tool is not None:
            seat.claimed.add(tool.index)
        return tool

    async def tool(self, agent: str, name: str, arguments: dict, run):
        """One tool call of a resumed run; run() is the call itself, through the turn rules' gate."""
        seat = self.seats[agent]
        tool = self._claim(seat, name, arguments)
        if tool is None:
            return await run()
        who = f"{agent} {name} {tool.id}"
        if tool.t0 == 0.0:          # the crash came before it started: it is new
            seat.at_edge = True
            await self._notify()
            await self._wait(who, "the end of the record", lambda: self.opened)
            return await run()
        await self._wait(who, f"{tool.needs} calls", lambda: self.opened or (
            self.low >= tool.needs and all(self.done[i] for i in tool.after)))
        if not tool.finished:
            seat.at_edge = True
            await self._notify()
            return await run()
        if self.pins is not None:
            await self.pins.before(agent)       # its commits so far, read before its first command
        token = TOOL.set(tool)
        self.running[id(tool)] = who
        result, raised = "", None
        try:
            result = await run()
        except (LimitExceededError, PlaybackRefused, DryRunDone):
            raise
        except Exception as error:  # noqa: BLE001 - the agent gets the record's result; the difference is kept
            raised = error
        finally:
            TOOL.reset(token)
            self.running.pop(id(tool), None)
        text = result if isinstance(result, str) else "".join(getattr(c, "text", "") for c in result or [])
        if self.pins is not None:
            text = await self.pins.after(tool, text)
            lost = [] if tool.job else await self.pins.lost(tool, text)
            if lost:
                self.lost.append(f"after its call {tool.id} {tool.agent}'s repository lacks {', '.join(lost[:4])}")
        if tool.job:
            self.jobs[tool.job] = time.monotonic()
        self._compare(tool, text, raised)
        self._finish(tool.end)
        await self._notify()
        if tool.error is not None:
            raise recorded_error(tool, raised)
        return tool.result

    def command(self) -> Planned | None:
        """The command call under way, when the record has it: a job of the record waits as long as it did there, and
        any other call until it ends, or well past its recorded time."""
        tool = TOOL.get()
        if tool is None:
            return None
        ran = max(0.0, tool.t1 - tool.t0)
        return Planned(ran, tool.job) if tool.job else Planned(max(4 * ran, ran + OVERRUN_S), None)

    def job_ended(self, job: str) -> None:
        """A recorded job's command returned: its commits are dated, then it is done."""
        op = next((op for op in self.record.ops if isinstance(op, Job) and op.id == job), None)
        if op is None or self.done[op.end] or self.failure is not None:
            return

        async def end() -> None:
            try:
                if self.pins is not None:
                    await self.pins.after(op)
                self._finish(op.end)
                await self._notify()
            except (PlaybackRefused, DryRunDone):
                pass                    # every waiter raises it
            except Exception as error:  # noqa: BLE001 - a job that cannot be dated stops the resume
                self.failure = self.failure or PlaybackRefused(f"job {job}: {error}")
        self.tasks.append(asyncio.ensure_future(end()))

    def _compare(self, tool: Tool, text: str, raised: Exception | None) -> None:
        shown = message_of(raised) if raised is not None else text
        recorded = tool.error.message if tool.error is not None else tool.text
        if tool.error is not None and tool.error.type == "timeout" and isinstance(raised, TimeoutError):
            shown = recorded
        match = match_of(recorded, shown)
        self.matches[tool.agent][match] += 1
        if match != "exact":
            self._differs(tool.agent, tool.name, recorded, shown, tool.command, match=match, call=tool.call,
                          id=tool.id)

    def _differs(self, agent: str, what: str, recorded: str, played: str, command: str, **more) -> None:
        match = more.pop("match", None) or match_of(recorded, played)
        row = {"agent": agent, "what": what, "match": match, **more}
        if match == "differs":
            row["cause"] = cause_of(recorded, played, command)
        at = next((i for i, (a, b) in enumerate(zip(recorded, played)) if a != b), min(len(recorded), len(played)))
        self.differences.append({**row, "recorded": recorded[at:at + SHOWN], "played": played[at:at + SHOWN]})
        transcript().info({RESUME_TAG: self.differences[-1]})

    # ---------------------------------------------------------------- the gate
    def _sequence(self, recorded: int) -> int:
        """A board sequence of the record as the new board numbers the same post: the sequence counts every read too."""
        n = sum(1 for m in self.record.posts if value(m, "sequence") <= recorded)
        own = posts()
        return own[min(n, len(own)) - 1].sequence if n and own else 0

    async def _open(self) -> None:
        problems = []
        live = live_record().messages
        for name, seat in self.seats.items():
            held = seat.held if seat.held is not None else (None if seat.record.unfinished else live.get(name))
            if held is not None and seat.record.messages:
                problem = held_problem(seat.record, held)
                if problem:
                    problems.append(f"{name}: {problem}")
        problems += self._state_problems()
        if self.pins is not None and self.record.push_head:
            missing = await self.pins.missing([p["head"] for p in self.record.pushes] + [self.record.push_head])
            problems += [f"the team remote lacks the recorded commit {sha}" for sha in missing]
        elif self.record.push_head and store_as(Pushes).head != self.record.push_head:
            problems.append(f"the team's shared result is at {store_as(Pushes).head}, the record's at "
                            f"{self.record.push_head}")
        if not self.accept:
            problems += self.lost
        if problems:
            self._fail(PlaybackRefused("the resumed run is not where the record left it: " + "; ".join(problems)))
        self._restore()
        if self.dry:
            self._fail(DryRunDone())
        self.opened = True
        block = self.block()
        store().set(RESUME_TAG, block)
        transcript().info({RESUME_TAG: {"live": block["live_from_call"], "recorded_usd": block["recorded_usd"]}})

    def _state_problems(self) -> list[str]:
        st, was = store_as(TurnState), self.record.store
        found = []
        for key in ("calls_used", "activations", "ended"):
            now, then = dict(getattr(st, key)), dict(was.get(f"TurnState:{key}") or {})
            wrong = sorted(a for a in now.keys() | then.keys() if now.get(a) != then.get(a))
            if wrong:
                found.append(f"TurnState.{key} differs for {', '.join(wrong[:5])}: "
                             f"{[(then.get(a), now.get(a)) for a in wrong[:5]]} (recorded, now)")
        mine = [(m.sender, m.content) for m in posts()]
        theirs = [(value(m, "sender"), value(m, "content")) for m in self.record.posts]
        if mine[:len(theirs)] != theirs:
            at = next((i for i, (a, b) in enumerate(zip(mine, theirs)) if a != b), min(len(mine), len(theirs)))
            found.append(f"the board's post {at + 1} of {len(theirs)} differs")
        return found

    def _restore(self) -> None:
        """What the clock and the board's numbering give the new run: the time each round and the run had left, the
        posts each agent was told of, the pushes the harness saw."""
        st, now = store_as(TurnState), time.time()
        if self.record.started_at:
            st.started_at = now - (self.record.crashed_at - self.record.started_at)
        for name, under_way in live_record().rounds.items():
            start = self.seats[name].record.starts.get(under_way["round"])
            if start:
                under_way["t0"] = now - max(0.0, self.record.crashed_at - start)
        st.notice_seen = {a: self._sequence(seen) for a, seen in self.record.notice_seen.items()}
        if self.record.push_head:
            pushes = store_as(Pushes)
            pushes.pushes, pushes.head = list(self.record.pushes), self.record.push_head

    # ---------------------------------------------------------------- what it did
    def block(self) -> dict:
        """The resume's facts, for the sample store and run.json "resume"."""
        return {**self.source, "recorded_usd": round(self.record.spent_usd, 6),
                "recorded_calls_without_cost": self.record.unpriced,
                "calls_cut_by_the_crash": sum(1 for s in self.seats.values() for c in s.record.calls if c.crashed),
                "live_from_call": {name: seat.record.edge + 1 for name, seat in self.seats.items()},
                "differences": dict(sum(self.matches.values(), Counter())), "lost_git_objects": self.lost}

    def report(self) -> dict:
        agents = {}
        for name, seat in self.seats.items():
            agents[name] = {"played": seat.made, "recorded": seat.record.edge, "matches": dict(self.matches[name]),
                            "ready": seat.at_edge and seat.made == seat.record.edge,
                            "live_from_call": seat.record.edge + 1}
        refused = str(self.failure) if isinstance(self.failure, PlaybackRefused) else None
        return {**self.source, "complete": self.opened or isinstance(self.failure, DryRunDone), "refused": refused,
                "ops_done": sum(self.done), "ops": len(self.done), "recorded_usd": round(self.record.spent_usd, 6),
                "agents": agents, "differences": self.differences, "lost": self.lost,
                "commits": self.pins.summary() if self.pins is not None else None}


# -------------------------------------------------------------------------------------------------- comparing messages

def value(item, key: str):
    return item.get(key) if isinstance(item, dict) else getattr(item, key)


def posts() -> list:
    """The new board's posts, the records of who came and went left out."""
    from orbit.communication.state import CommunicationState
    return [m for m in store_as(CommunicationState).messages if not is_record(m)]


def described(op: Tool | Job | None) -> str:
    if op is None:
        return "none"
    return f"the end of job {op.id}" if isinstance(op, Job) else f"{op.agent}'s {op.name} {op.id}"


def message_of(error: Exception) -> str:
    return str(getattr(error, "message", None) or error)


def recorded_error(tool: Tool, raised: Exception | None) -> Exception:
    """An exception Inspect shows the agent as the recorded error."""
    if isinstance(raised, Refused):
        return Refused(tool.error.message)
    if tool.error.type == "timeout" and not tool.text:
        return TimeoutError()
    return ToolError(tool.error.message)


def shape(message) -> tuple:
    """What a provider reads of a message: its role, its content with each reasoning block's text, signature and
    redaction, its tool calls, and a tool result's call and error."""
    content = message.content
    if not isinstance(content, str):
        content = tuple(tuple(sorted((k, repr(v)) for k, v in block.model_dump(exclude_none=True).items()))
                        for block in content)
    calls = tuple((c.id, c.function, repr(sorted((c.arguments or {}).items())))
                  for c in getattr(message, "tool_calls", None) or [])
    error = getattr(message, "error", None)
    return (message.role, content, calls, getattr(message, "tool_call_id", None) if message.role == "tool" else None,
            error.message if error else None)


def first_difference(want: list, have: list) -> str | None:
    """Where `have` stops being `want` and anything after it."""
    for i, message in enumerate(want):
        if i >= len(have):
            return f"message {i + 1} of {len(want)} ({message.role}) is missing"
        a, b = shape(message), shape(have[i])
        if a != b:
            names = ("role", "content", "tool calls", "tool call id", "error")
            part = next(n for n, x, y in zip(names, a, b) if x != y)
            return (f"message {i + 1} of {len(want)} ({message.role}) has another {part}: "
                    f"recorded {str(a)[:SHOWN]!r}, now {str(b)[:SHOWN]!r}")
    return None


def held_problem(record: AgentRecord, held: list) -> str | None:
    """Whether the conversation the agent holds is the recorded one, and nothing more where the crash cut a model call:
    a round's message added since is new, and any other message more is not."""
    problem = first_difference(record.messages, held)
    if problem:
        return problem
    cut = {t.id for t in record.calls[record.edge - 1].tools if not t.finished} if record.unfinished else set()
    more = [m for m in held[len(record.messages):] if getattr(m, "tool_call_id", None) not in cut or m.role != "tool"]
    if more and record.calls[-1].crashed:
        return f"it holds {len(more)} messages more than the recorded call"
    if any(not (m.role == "user" and ROUND_TAG in (m.metadata or {})) for m in more):
        return f"it holds {len(more)} messages the record lacks"
    return None


def sent_messages(record: AgentRecord) -> list:
    """The recorded conversation as the provider got it: the system message without the agent loop's paragraph, and each
    text the filter added in its place (TurnState.added)."""
    out = []
    for i, message in enumerate(record.messages):
        if i == 0 and message.role == "system" and isinstance(message.content, str):
            text = provider_system_text(message.content)
            if not text:
                continue
            message = message.model_copy(update={"content": text})
        mine = [e for e in record.added if not e.get("boundary")]
        for entry in mine:
            if entry.get("into") == message.id:
                message = with_paragraph(message, entry["text"])
        out += [message, *(ChatMessageUser(content=e["text"]) for e in mine if e.get("after") == message.id)]
    return out


def sent_problem(record: AgentRecord, messages: list) -> str | None:
    """Whether a first live call sends the recorded messages, then what is new: for the call the crash cut nothing is,
    but a notice of posts made since may end its last message; any other first live call may add new messages."""
    want = sent_messages(record)
    if not want:
        return None
    last = len(want) - 1
    problem = first_difference(want[:last], messages)
    if problem:
        return problem
    if len(messages) <= last:
        return f"message {last + 1} of {len(want)} is missing"
    a, b = shape(want[last]), shape(messages[last])
    grown = a[0] == b[0] and a[2:4] == b[2:4] and \
        seen_text(messages[last]).startswith(seen_text(want[last]).rstrip("\n"))
    if a != b and not grown:
        return first_difference(want[last:], messages[last:])
    if record.calls[-1].crashed and len(messages) > len(want):
        return f"it sends {len(messages) - len(want)} messages more than the recorded call"
    return None


def seen_text(message) -> str:
    error = getattr(message, "error", None)
    return error.message if error else message.text
