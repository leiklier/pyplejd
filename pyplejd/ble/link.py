"""The one link to the mesh: whose turn it is, and what a write on it costs.

Every lamp is reached through one GATT connection that takes one write at a time, some
six to nine a second for the whole site. A software fade alone asks for a write every
150 ms per lamp, so a few lamps fading fill the link, and in a plain FIFO a command (a
finger on a dimmer) waits behind all of their steps. Here commands go first and fades
share what is left, in turn, and one write in `FADE_EVERY` however many commands come.
"""

import asyncio
import contextlib
import statistics
from collections import deque
from enum import IntEnum


class Priority(IntEnum):
    """Who goes first when several wait for the link."""

    COMMAND = 0
    FADE = 1


#: While fades wait, at least one write in this many is a fade's: a lamp left halfway
#: reports that level, and whoever asked for the fade may take it for somebody's hand.
FADE_EVERY = 5


class Link:
    """One write at a time; first come, first served within a priority.

    A fade is paced by its deadline: one that has waited skips the levels it missed.
    """

    def __init__(self):
        self._busy = False
        #: Commands that went ahead of a waiting fade since the last fade's turn.
        self._ahead = 0
        self._waiting = {priority: deque() for priority in Priority}

    @contextlib.asynccontextmanager
    async def turn(self, priority: Priority = Priority.COMMAND):
        await self._acquire(priority)
        try:
            yield
        finally:
            self._release()

    async def _acquire(self, priority: Priority):
        if not self._busy:
            # Whoever releases the link hands it straight on, so a free one has no queue.
            self._busy = True
            return
        turn = asyncio.get_running_loop().create_future()
        queue = self._waiting[priority]
        queue.append(turn)
        try:
            await turn
        except asyncio.CancelledError:
            if turn.done() and not turn.cancelled():
                # Cancelled just as its turn came: the next one gets it.
                self._release()
            elif turn in queue:
                queue.remove(turn)
            raise

    def _release(self):
        order = list(Priority)
        if self._ahead >= FADE_EVERY - 1:
            order.reverse()
        for priority in order:
            queue = self._waiting[priority]
            while queue:
                turn = queue.popleft()
                if not turn.done():
                    passed = priority is Priority.COMMAND and self._waiting[Priority.FADE]
                    self._ahead = self._ahead + 1 if passed else 0
                    turn.set_result(None)
                    return
        self._busy = False
        self._ahead = 0


class Timing:
    """How long the latest writes of one kind took, each from going out to its answer."""

    KEEP = 500

    def __init__(self):
        self._seconds = deque(maxlen=self.KEEP)

    def add(self, seconds: float):
        self._seconds.append(seconds)

    def summary(self) -> dict:
        if not self._seconds:
            return {"writes": 0}
        taken = sorted(self._seconds)
        return {
            "writes": len(taken),
            "median_ms": round(1000 * statistics.median(taken)),
            "p90_ms": round(1000 * taken[int(0.9 * (len(taken) - 1))]),
            "max_ms": round(1000 * taken[-1]),
        }
