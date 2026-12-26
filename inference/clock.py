"""Single clock source for the whole pipeline.

Every timestamp used in a duration comes from `monotonic()`. Wall-clock time is
recorded once per published record for people to read and is never used in a
duration.

The system clock is subject to NTP slew and step corrections. A step during an
inference would silently corrupt a latency measurement and could make it
negative. CLOCK_MONOTONIC never jumps, so durations computed from it are always
meaningful.

`time.monotonic()` in CPython on Linux is CLOCK_MONOTONIC. If a stage of this
pipeline is ever reimplemented in C++ or as a ROS 2 node, use CLOCK_MONOTONIC
or the ROS 2 steady clock respectively, so the same epoch is shared end to end.
"""

from __future__ import annotations

import datetime as _dt
import time

__all__ = ["monotonic", "wall_clock_iso", "CLOCK_NAME"]

CLOCK_NAME = "time.monotonic (CLOCK_MONOTONIC)"


def monotonic() -> float:
    """Seconds from an arbitrary fixed epoch. The only source for durations."""
    return time.monotonic()


def wall_clock_iso() -> str:
    """UTC wall time, ISO 8601 with milliseconds. Display only, never a duration."""
    return (
        _dt.datetime.now(_dt.timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )
