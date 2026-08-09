"""Global emergency stop — the kill switch.

A single, process-global, thread-safe switch that, once tripped, causes the
agent loop to halt immediately and every subsequent action to be denied at the
permission chokepoint until it is explicitly reset. It is the last line of
defense: whatever the planner wants, whatever a tool is about to do, an engaged
kill switch stops it.

Two enforcement points work together:
  * **Permission chokepoint** — the ``SafetyGuard`` checks the switch first in
    ``evaluate``; when engaged it denies *everything*, so no actuator runs. This
    is the authoritative gate and holds even if the switch is tripped from
    another thread mid-run.
  * **Loop halt** — the ``Agent`` checks the switch at the top of every step and
    returns immediately, so the loop stops rather than spinning through denials.

Scope note: tripping the switch prevents any *new* action from starting; a
single tool call already in flight (e.g. a running subprocess) completes, but
nothing further is permitted.

The switch can be tripped programmatically (``trip``), from a subscribed
listener, or from an OS signal via ``install_signal_handler``.
"""
from __future__ import annotations

import signal
import threading
import time
from typing import Callable, List, Optional


class KillSwitchEngaged(RuntimeError):
    """Raised by ``raise_if_engaged`` when the switch is active."""

    def __init__(self, reason: str) -> None:
        super().__init__(f"kill switch engaged: {reason}")
        self.reason = reason


class KillSwitch:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._engaged = False
        self._reason = ""
        self._engaged_at: Optional[float] = None
        self._listeners: List[Callable[[str], None]] = []

    def trip(self, reason: str = "emergency stop") -> None:
        """Engage the switch. Idempotent: re-tripping keeps the first reason."""
        notify = False
        with self._lock:
            if not self._engaged:
                self._engaged = True
                self._reason = reason
                self._engaged_at = time.time()
                notify = True
        if notify:
            for cb in list(self._listeners):
                try:
                    cb(reason)
                except Exception:  # noqa: BLE001 - a bad listener must not swallow the stop
                    pass

    # An alias that reads well at call sites: killswitch.engage("...").
    engage = trip

    def reset(self) -> None:
        """Disengage the switch, allowing actions again."""
        with self._lock:
            self._engaged = False
            self._reason = ""
            self._engaged_at = None

    def is_engaged(self) -> bool:
        with self._lock:
            return self._engaged

    @property
    def reason(self) -> str:
        with self._lock:
            return self._reason

    @property
    def engaged_at(self) -> Optional[float]:
        with self._lock:
            return self._engaged_at

    def raise_if_engaged(self) -> None:
        """Raise ``KillSwitchEngaged`` if active — for actuator backends that
        want to self-abort rather than check a boolean."""
        with self._lock:
            if self._engaged:
                raise KillSwitchEngaged(self._reason)

    def subscribe(self, listener: Callable[[str], None]) -> None:
        with self._lock:
            self._listeners.append(listener)

    def __bool__(self) -> bool:
        return self.is_engaged()


# --- process-global default switch ---------------------------------------
_default = KillSwitch()


def default_switch() -> KillSwitch:
    """The shared, process-global kill switch."""
    return _default


def trip(reason: str = "emergency stop") -> None:
    _default.trip(reason)


# Alias for symmetry with the class.
engage = trip


def reset() -> None:
    _default.reset()


def is_engaged() -> bool:
    return _default.is_engaged()


def install_signal_handler(
    sig: Optional[int] = None, switch: Optional[KillSwitch] = None
) -> int:
    """Wire an OS signal to trip the switch (default: SIGUSR1).

    Lets an operator hit the emergency stop from outside the process, e.g.
    ``kill -USR1 <pid>``. Returns the signal number that was installed.
    """
    target = switch if switch is not None else _default
    if sig is None:
        sig = getattr(signal, "SIGUSR1", signal.SIGTERM)

    def _handler(signum, _frame):
        target.trip(f"signal {signum}")

    signal.signal(sig, _handler)
    return sig
