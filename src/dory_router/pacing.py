"""Keep multi-day GPU runs gentle on a laptop: work sessions with rest breaks, plus a heat guard.

The runner calls `Pacer.before_answer()` before every model request:

- after `work_s` seconds of work it rests for at least `rest_s`, then continues as soon as the
  GPU has cooled to `resume_at_c` (no manual restart needed);
- whenever the GPU is at or above `pause_at_c`, it waits until it is back down to `resume_at_c`.

During a rest llama-server stays loaded but idle, so the GPU draws next to nothing.
"""

from __future__ import annotations

import subprocess
import time
from collections.abc import Callable


def gpu_temp_c() -> int | None:
    """Current GPU temperature in °C from nvidia-smi, or None if it can't be read."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        ).stdout
        return int(out.split()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


class Pacer:
    """Decides when a long run should pause. Clock, sleep and thermometer are injectable."""

    def __init__(
        self,
        work_s: float,
        rest_s: float,
        pause_at_c: int,
        resume_at_c: int,
        *,
        read_temp: Callable[[], int | None] = gpu_temp_c,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        log: Callable[[str], None] = print,
        poll_s: float = 60.0,
    ) -> None:
        self.work_s, self.rest_s = work_s, rest_s
        self.pause_at_c, self.resume_at_c = pause_at_c, resume_at_c
        self.poll_s = poll_s
        self._read_temp, self._sleep, self._clock, self._log = read_temp, sleep, clock, log
        self._session_start = clock()
        self._warned = False

    def before_answer(self) -> int | None:
        """Block until it's fine to run the next answer; return the GPU temperature then."""
        if self._clock() - self._session_start >= self.work_s:
            self._log(f"worked {self.work_s / 3600:.1f} h: resting {self.rest_s / 3600:.1f} h")
            self._sleep(self.rest_s)
            temp = self._wait_until_cool()
            self._session_start = self._clock()
            return temp
        temp = self._temp()
        if temp is not None and temp >= self.pause_at_c:
            self._log(f"GPU at {temp} °C: pausing until it is down to {self.resume_at_c} °C")
            temp = self._wait_until_cool()
        return temp

    def _wait_until_cool(self) -> int | None:
        while True:
            temp = self._temp()
            if temp is None or temp <= self.resume_at_c:
                self._log(f"GPU at {temp} °C: continuing")
                return temp
            self._sleep(self.poll_s)

    def _temp(self) -> int | None:
        temp = self._read_temp()
        if temp is None and not self._warned:
            self._log(
                "cannot read the GPU temperature (nvidia-smi): heat guard off, rests still on"
            )
            self._warned = True
        return temp
