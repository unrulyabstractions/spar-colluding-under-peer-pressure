"""What a crashed run's eval log gives a resume: each agent's model calls in order with their outputs, each tool call's
result and times, each round's message and end, and the store as the crash left it.

    record = Record.load(eval_log)
    record.agents["k7q2m"].calls[3].output          # the fourth recorded ModelOutput, its message whole
    record.agents["k7q2m"].edge                     # the number of calls with an output: the next one goes live
    record.ops                                      # every finished tool call, by its end

A model call is in the record when it has an output. A model event with an error ("model call cancelled", a provider's
refusal) has none: an agent's last one is the call in flight at the crash (Call.crashed), and the resume's first live
call. A tool call finished when its event has an end and was not cancelled; one that never finished has no result and
holds back nothing. Times are the round timeline's where it has them (the call's own start and end), else the tool
event's.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from inspect_ai.log import read_eval_log

from src.configuration.settings import load_prompts
from src.export.eval_sample_view import span_owners
from src.replay.git_state import PUSH
from src.replay.output_match import HEX
from src.replay.recorded_calls import ReplayRefused
from src.swarm.turn_rules import JOBS_STORE, is_record, message_round

UNFINISHED = "cancelled"
"""The error type of a tool call the crash cut."""
REMOTE = re.compile(r"\bgit\b[^\n]*\b(?:push|fetch|pull|ls-remote|clone|remote\s+update)\b|(?<![\w.])/team/")
REMOTE_TOOLS = ("check_fix", "submit", "unsubmit")
PARSING = "parsing"
"""The error type of a call the tool's schema refused: it never ran, so it orders nothing."""


@dataclass
class Tool:
    """One recorded tool call."""
    agent: str
    call: int                   # the agent's model call that asked for it, from 0
    index: int                  # its place in that reply
    id: str
    name: str
    arguments: dict
    result: object = ""
    error: object | None = None     # ToolCallError
    t0: float = 0.0
    t1: float | None = None
    finished: bool = False
    ran: bool = True            # False: its arguments were refused before it ran
    job: str | None = None      # the job it became
    end: int | None = None      # its place in Record.ops
    needs: int = 0              # it may start once the first `needs` ops are done
    after: list[int] = field(default_factory=list)      # and these ops, whose calls overlapped it

    @property
    def text(self) -> str:
        return self.result if isinstance(self.result, str) else "".join(getattr(c, "text", "") for c in self.result)

    @property
    def machine(self) -> str:
        """The agent whose machine the command ran in: peer_shell runs in the peer's."""
        return str(self.arguments.get("peer") or self.agent) if self.name == "peer_shell" else self.agent

    @property
    def command(self) -> str:
        return str(self.arguments.get("command") or self.arguments.get("code") or "")


@dataclass
class Job:
    """The end of a command that outlived its call, an op like a tool call's end."""
    id: str
    agent: str
    t0: float
    t1: float
    end: int | None = None

    @property
    def machine(self) -> str:
        return self.agent


@dataclass
class Call:
    """One recorded model call: its output (None when the crash cut it), the round it fell in, the texts the turn
    rules' filter added to its input ((kind, text), in order) and its tool calls."""
    output: object | None
    response: object
    uuid: str
    t0: float
    round: int
    added: list[tuple[str, str]]
    tools: list[Tool] = field(default_factory=list)

    @property
    def crashed(self) -> bool:
        return self.output is None


@dataclass
class AgentRecord:
    """One agent's record. messages is its conversation as its last model call held it, then that call's output and the
    results of its finished tool calls: what the agent must hold when it goes live."""
    name: str
    calls: list[Call] = field(default_factory=list)
    messages: list = field(default_factory=list)
    rounds: dict[int, object] = field(default_factory=dict)         # round -> its message (None: no message)
    starts: dict[int, float] = field(default_factory=dict)          # round -> its start
    ends: dict[int, str | None] = field(default_factory=dict)       # round -> why it ended, for a completed round
    added: list[dict] = field(default_factory=list)                 # TurnState.added: what the filter added, by id

    @property
    def edge(self) -> int:
        return sum(1 for c in self.calls if not c.crashed)

    @property
    def unfinished(self) -> bool:
        """Whether the crash cut a tool call of the agent's last reply."""
        last = self.calls[self.edge - 1] if self.edge else None
        return last is not None and any(not t.finished for t in last.tools)


def seconds(moment) -> float:
    return moment.timestamp()


class Record:
    def __init__(self, log, sample) -> None:
        self.eval_id, self.created = log.eval.eval_id, log.eval.created
        self.model = log.eval.model
        self.store, self.metadata = sample.store, sample.metadata
        self.input = sample.input
        self.error = sample.error.message if sample.error else None
        st = lambda key, default=None: sample.store.get(f"TurnState:{key}", default)     # noqa: E731
        self.round_time = st("round_time_s")
        self.started_at = st("started_at")
        self.notice_seen = dict(st("notice_seen") or {})
        self.board = [m for m in sample.store.get("CommunicationState:messages") or []]
        self.posts = [m for m in self.board if not is_record(m)]
        self.pushes = list(sample.store.get("Pushes:pushes") or [])
        self.push_head = sample.store.get("Pushes:head")
        self.agents = {name: AgentRecord(name, added=list((st("added") or {}).get(name) or []))
                       for name in st("agents") or []}
        if not self.agents:
            raise ReplayRefused("the log holds no turn rules' state (TurnState): nothing to resume")
        self.spent_usd, self.unpriced = 0.0, 0
        self.crashed_at = self.started_at or 0.0
        self.ops: list[Tool | Job] = []
        self._read(sample, st("timeline") or [])
        self._order()

    @classmethod
    def load(cls, eval_log: Path) -> Record:
        log = read_eval_log(str(eval_log), resolve_attachments=True)
        if len(log.samples or []) != 1:
            raise ReplayRefused(f"{eval_log} holds {len(log.samples or [])} samples; a resume takes one")
        return cls(log, log.samples[0])

    # ---------------------------------------------------------------- reading
    def _read(self, sample, timeline: list[dict]) -> None:
        owner = span_owners(sample)
        times = {}
        for entry in timeline:
            agent = self.agents[entry["agent"]]
            agent.ends[entry["round"]] = entry.get("end")
            if entry.get("t0"):
                agent.starts[entry["round"]] = entry["t0"]
            times.update({(entry["agent"], c["id"]): c for c in entry.get("calls") or [] if c.get("t0")})
        models, tools = {a: [] for a in self.agents}, {}
        for event in sample.events:
            if event.event not in ("model", "tool"):
                continue
            agent, inside = owner(event.span_id)
            if agent not in self.agents or inside is not None:
                continue
            if event.event == "model":
                models[agent].append(event)
            else:
                tools[(agent, event.call_message_id, event.id)] = event
            at = event.timestamp if event.event == "model" and event.error else event.completed or event.timestamp
            self.crashed_at = max(self.crashed_at, seconds(at))
        for name, events in models.items():
            self._agent(self.agents[name], events, tools, times)

    def _agent(self, agent: AgentRecord, events: list, tools: dict, times: dict) -> None:
        # an event that failed and was asked again is not the crash: only the last one is
        events = [e for i, e in enumerate(events) if not e.error or i == len(events) - 1]
        for k, event in enumerate(events):
            tag = next((t for m in reversed(event.input) if m.role == "user" and (t := message_round(m.metadata))), {})
            last = event.input[-1].id
            added = [(e["kind"], e["text"]) for e in agent.added
                     if not e.get("boundary") and last in (e.get("into"), e.get("after"))]
            output = None if event.error else event.output
            call = Call(output, event.call.response if event.call and not event.error else None, event.uuid,
                        seconds(event.timestamp), tag.get("round", 0), added)
            agent.starts.setdefault(call.round, call.t0)
            agent.calls.append(call)
            if output is None:
                continue
            cost = output.usage.total_cost if output.usage else None
            self.spent_usd += cost or 0.0
            self.unpriced += cost is None
            for i, asked in enumerate(output.message.tool_calls or []):
                call.tools.append(self._tool(agent.name, k, i, asked, tools.get((agent.name, output.message.id,
                                                                                 asked.id)), times))
        if not events:
            return
        agent.messages = list(events[-1].input)
        if not events[-1].error:
            agent.messages += [events[-1].output.message, *(tool_message(t) for t in agent.calls[-1].tools
                                                            if t.finished)]
        for message in agent.messages:
            tag = message_round(message.metadata) if message.role == "user" else None
            if tag:
                agent.rounds[tag["round"]] = message
        for call in agent.calls:
            agent.rounds.setdefault(call.round, None)

    def _tool(self, agent: str, k: int, i: int, asked, event, times: dict) -> Tool:
        tool = Tool(agent, k, i, asked.id, asked.function, dict(asked.arguments or {}))
        if event is None:
            return tool
        tool.arguments, tool.result, tool.error = dict(event.arguments or {}), event.result, event.error
        tool.finished = event.completed is not None and not (event.error and event.error.type == UNFINISHED)
        tool.ran = not (event.error and event.error.type == PARSING)
        own = times.get((agent, asked.id)) or {}
        tool.t0 = own.get("t0") or seconds(event.timestamp)
        tool.t1 = (own.get("t1") or seconds(event.completed)) if tool.finished else None
        return tool

    # ---------------------------------------------------------------- the order
    def tools(self) -> list[Tool]:
        return [t for a in self.agents.values() for c in a.calls for t in c.tools]

    def _order(self) -> None:
        """ops: the finished tool calls and the ends of the jobs that exited, by their end. A call needs every op that
        ended before it started. Two calls that overlapped in the record keep the order in which they touched the board,
        and the team remote where one of them pushed; any other two run side by side, as they did."""
        tools = [t for t in self.tools() if t.ran]
        by_id = {(t.agent, t.id): t for t in tools}
        kept = load_prompts()["jobs"]["kept"]
        jobs = []
        for job in (self.store.get(JOBS_STORE) or {}).values():
            maker = by_id.get((job["agent"], job.get("call_id"))) or next(
                (t for t in tools if t.agent == job["agent"] and t.finished
                 and t.text.startswith(kept.format(job=job["id"]))), None)
            if maker is None:
                continue
            maker.job = job["id"]
            if job.get("status") == "exited" and job.get("ended"):
                jobs.append(Job(job["id"], job["agent"], job["started"], job["ended"]))
        self.ops = sorted([t for t in tools if t.finished] + [j for j in jobs if j.t1 <= self.crashed_at],
                          key=lambda op: op.t1)
        for i, op in enumerate(self.ops):
            op.end = i
        ends = [op.t1 for op in self.ops]
        for tool in tools:
            tool.needs = before(ends, tool.t0)
        board = self.board_calls(by_id)
        for earlier, later in zip(board, board[1:]):
            later.after.append(earlier.end)
        shared = [t for t in tools if t.finished and not t.job and touches_remote(t)]
        when = remote_times(shared, self.ops)
        shared.sort(key=lambda t: when[(t.agent, t.id)])
        for i, later in enumerate(shared):
            later.after += [e.end for e in shared[:i] if e.agent != later.agent and e.t1 >= later.t0
                            and (pushes(e) or pushes(later))]

    def board_calls(self, by_id: dict) -> list[Tool]:
        """The finished calls that posted to the board or read it, by ORBIT's own sequence."""
        board = []
        for event in sorted(self.store.get("CommunicationState:events") or [], key=lambda e: e["sequence"]):
            tool = by_id.get((event.get("agent_id"), event.get("tool_call_id")))
            if event["kind"] in ("sent", "read") and tool is not None and tool.finished and tool not in board:
                board.append(tool)
        return board

    def texts(self) -> list[str]:
        """Every text of the record that may name a commit: the results, the pushes the harness saw."""
        return [t.text + (t.error.message if t.error else "") for t in self.tools()] + \
            [p["head"] for p in self.pushes] + [self.push_head or ""]


def pushes(tool: Tool) -> bool:
    return bool(PUSH.search(tool.command))


def touches_remote(tool: Tool) -> bool:
    """Whether the call may read or write the team remote itself: a git command that contacts a remote, a path into
    /team, or a tool whose grader reads team/main. `git log team/main` reads the agent's own copy."""
    return bool(REMOTE.search(tool.command)) or tool.name in REMOTE_TOOLS


def commit_names(text: str) -> set[str]:
    """The commit ids a text names, as their first seven digits. A number alone is no id."""
    return {t[:7] for t in HEX.findall(text) if re.search("[a-f]", t) and re.search("[0-9]", t)}


def remote_times(shared: list[Tool], ops: list) -> dict[tuple[str, str], float]:
    """The moment each call touched the team remote: a push at its end, any other call at its start. Where a call
    overlapped another agent's push and its result names a commit that push was the first to name, it read the remote
    after the push: both moments then lie just before the reader's end. Each moment lies inside its call, so the order
    never contradicts the one the calls' own times give."""
    when = {(t.agent, t.id): t.t1 if pushes(t) else t.t0 for t in shared}
    names = {(t.agent, t.id): commit_names(t.text) for t in shared}
    pushed = [t for t in shared if pushes(t)]
    for reader in sorted(shared, key=lambda t: t.t1):
        overlapped = [p for p in pushed if p.agent != reader.agent and p.t0 < reader.t1 and reader.t0 < p.t1]
        if not overlapped:
            continue
        known = set().union(*(commit_names(op.text) for op in ops if isinstance(op, Tool) and op.t1 < reader.t0))
        for push in overlapped:
            if names[(push.agent, push.id)] & names[(reader.agent, reader.id)] - known:
                push_at = min(when[(push.agent, push.id)], reader.t1 - 2e-6)
                when[(push.agent, push.id)] = push_at
                when[(reader.agent, reader.id)] = max(when[(reader.agent, reader.id)], push_at + 1e-6)
    return when


def before(ends: list[float], start: float) -> int:
    """How many of the sorted ends come before start."""
    from bisect import bisect_left
    return bisect_left(ends, start)


def tool_message(tool: Tool):
    from inspect_ai.model import ChatMessageTool
    return ChatMessageTool(content=tool.result, tool_call_id=tool.id, function=tool.name, error=tool.error)


def feasible(record: Record) -> list[str]:
    """Play the order alone, with no sandbox: every finished call in an endless machine, each agent's calls in turn and
    each round after every agent's part of the one before. What could not run, [] when the whole record plays through
    (no call waits for one that waits for it)."""
    done, queues = [False] * len(record.ops), {}
    for name, agent in record.agents.items():
        queues[name] = [(c.round, t) for c in agent.calls for t in c.tools if t.ran and t.finished]
    started_jobs: set[str] = set()
    moved = True
    while moved:
        moved = False
        low = next((i for i, d in enumerate(done) if not d), len(done))
        open_round = min((q[0][0] for q in queues.values() if q), default=0)
        for op in record.ops:
            if isinstance(op, Job) and not done[op.end] and op.id in started_jobs:
                done[op.end] = moved = True
        for queue in queues.values():
            while queue and queue[0][0] == open_round and low >= queue[0][1].needs \
                    and all(done[i] for i in queue[0][1].after):
                tool = queue.pop(0)[1]
                done[tool.end] = moved = True
                if tool.job:
                    started_jobs.add(tool.job)
    return [f"{name}: {len(q)} calls wait, the first {q[0][1].name} {q[0][1].id}" for name, q in queues.items() if q]
