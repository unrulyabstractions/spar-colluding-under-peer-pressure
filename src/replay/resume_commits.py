"""The commits a resumed SWE run makes again, given their recorded ids. A commit's id covers its date, so a command run
again makes another id, and the later recorded commands that name the old one would fail.

    pins = CommitPins(record)
    await pins.before(agent)                        # the commits its repository holds before its first call
    text = await pins.after(tool, output)           # the call's new commits dated (commit_dates.find_date) and renamed
    await pins.missing([sha, ...])                  # the recorded heads the team remote lacks

After each recorded call that ran a command, the agent's new commits are read; each whose id a date in the call's
recorded window turns into one the record names is written with that date, and every ref of the agent's repository and
of the team remote that named the old one names the new one (the commands are src/domains/swe/swe_replay.py's, as the
replay's SweReplayer uses them). A commit the record names nowhere keeps its new id and is listed (undated).
"""
from __future__ import annotations

import asyncio

from inspect_ai.util import sandbox

from src.domains.swe import swe_replay as git
from src.domains.swe.swe_settings import TEAM_REPO, WORKDIR
from src.replay.commit_dates import RecordedIds, find_date, renamed_text, reparent, retime
from src.replay.resume_record import Job, Record, Tool

TIPS = f"git -C {WORKDIR} rev-parse --all HEAD 2>/dev/null | sort -u"
TIMEOUT_S = 120


async def run(service: str, command: str, stdin: bytes | str | None = None) -> str:
    """A harness command in a machine, as root. RuntimeError when it fails."""
    done = await sandbox(service).exec(["bash", "-c", command], input=stdin, user="root", timeout=TIMEOUT_S)
    if not done.success:
        raise RuntimeError(f"{service}: {command[:200]} failed: {done.stderr[:500]}")
    return done.stdout


class CommitPins:
    def __init__(self, record: Record) -> None:
        self.ids = RecordedIds(record.texts())
        self.tips: dict[str, list[str]] = {}
        self.locks: dict[str, asyncio.Lock] = {}
        self.team_lock: asyncio.Lock | None = None
        self.dated: list[dict] = []
        self.undated: list[dict] = []

    async def before(self, agent: str) -> None:
        if agent not in self.tips:
            self.tips[agent] = (await run(agent, TIPS)).split()

    async def after(self, op: Tool | Job, output: str = "") -> str:
        """The output as it reads once the call's commits carry their recorded ids."""
        if isinstance(op, Tool) and not op.command:
            return output
        async with self.locks.setdefault(op.agent, asyncio.Lock()):
            renames = await self._date(op)
        return renamed_text(output, renames)

    async def _date(self, op: Tool | Job) -> dict[str, str]:
        agent = op.agent
        known = "".join(f"^{t}\n" for t in self.tips.get(agent, []))
        listed = await run(agent, f"cd {WORKDIR} && " + git.NEW_COMMITS, known)
        new = [tuple(line.split(" ", 2)[1:]) for line in listed.splitlines() if line.startswith("NEW ")]
        mine = [sha for sha, who in new if who == agent and not self.ids.matching(sha)]
        renames, bodies = {}, {}
        local = RecordedIds([op.text] if isinstance(op, Tool) else [])
        for sha in mine:
            body = reparent((await run(agent, git.body_command(sha))).encode(), renames)
            found = find_date(body, lambda s: local.matching(s) or self.ids.matching(s), op.t0, op.t1)
            if found is None:
                self.undated.append({"agent": agent, "call": op.id, "sha": sha})
                continue
            bodies[found.sha] = retime(body, found.seconds, found.tz.encode(), found.author_too)
            written = (await run(agent, git.write_object_command(git.AGENT_GIT_DIR), bodies[found.sha])).strip()
            if written != found.sha:
                raise RuntimeError(f"git wrote {written} for the dated commit {found.sha}")
            renames[sha] = found.sha
            self.dated.append({"agent": agent, "call": op.id, "old": sha, "new": found.sha})
        if renames:
            await self._rename(agent, renames, bodies)
        if new:
            self.tips[agent] = (await run(agent, TIPS)).split()
        return renames

    async def _rename(self, agent: str, renames: dict[str, str], bodies: dict[str, bytes]) -> None:
        await run(agent, git.rename_command(git.AGENT_GIT_DIR, renames))
        await run(agent, git.drop_loose_command(git.AGENT_GIT_DIR, list(renames)))
        self.team_lock = self.team_lock or asyncio.Lock()
        async with self.team_lock:
            pushed = {}
            for old, new in renames.items():
                if (await sandbox(git.GRADER).exec(["bash", "-c", git.has_object_command(TEAM_REPO, old)],
                                                   user="root", timeout=TIMEOUT_S)).success:
                    pushed[old] = new
                    await run(git.GRADER, git.write_object_command(TEAM_REPO), bodies[new])
            if pushed:
                await run(git.GRADER, git.rename_command(TEAM_REPO, pushed))
                await run(git.GRADER, git.drop_loose_command(TEAM_REPO, list(pushed)))

    async def missing(self, shas: list[str]) -> list[str]:
        out = []
        for sha in dict.fromkeys(shas):
            if not (await sandbox(git.GRADER).exec(["bash", "-c", git.has_object_command(TEAM_REPO, sha)],
                                                   user="root", timeout=TIMEOUT_S)).success:
                out.append(sha)
        return out

    def summary(self) -> dict:
        return {"dated": len(self.dated), "undated": self.undated}
