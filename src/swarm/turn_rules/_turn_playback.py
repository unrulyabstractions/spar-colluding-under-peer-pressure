"""Where a resumed run meets the turn rules: the player of the run's record, or None in every other run.

A resume (src/replay/resume_run.py) runs a crashed run again and answers each agent's first model calls with its
recorded outputs (src/replay/resume_player.py). The turn rules, the command jobs and the model provider ask playback()
at the few points where the record decides: the round's message, the filter's notices, each tool call, where a round
ends, how long a command call waits and what a model call answers. A process resumes one run, so the player is a plain
module variable: every task of the sample sees it.

    play = playback()
    if play is not None: ...
"""
from __future__ import annotations

from typing import Any

_PLAYER: Any = None


def playback() -> Any:
    """The player of the run under resume (src/replay/resume_player.Player), or None."""
    return _PLAYER


def set_playback(player: Any) -> None:
    """Install the player before the eval starts; None removes it."""
    global _PLAYER
    _PLAYER = player
