"""Tests for the work/rest schedule and heat guard (fake clock, sleep and thermometer)."""

from collections.abc import Iterator

from dory_router.pacing import Pacer, gpu_temp_c


class FakeTime:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.now += s


def make(temps: Iterator[int | None], t: FakeTime, logs: list[str]) -> Pacer:
    return Pacer(
        work_s=5 * 3600,
        rest_s=3600,
        pause_at_c=83,
        resume_at_c=70,
        read_temp=lambda: next(temps),
        sleep=t.sleep,
        clock=t.clock,
        log=logs.append,
        poll_s=60,
    )


def test_cool_gpu_never_waits() -> None:
    t, logs = FakeTime(), []
    pacer = make(iter([60, 75, 82]), t, logs)
    assert [pacer.before_answer() for _ in range(3)] == [60, 75, 82]
    assert t.sleeps == [] and logs == []


def test_hot_gpu_waits_until_cool() -> None:
    t, logs = FakeTime(), []
    pacer = make(iter([85, 80, 74, 70]), t, logs)
    assert pacer.before_answer() == 70
    assert t.sleeps == [60, 60]  # 80 and 74 are still above 70
    assert "pausing" in logs[0]


def test_rests_after_work_session_then_resumes_when_cool() -> None:
    t, logs = FakeTime(), []
    pacer = make(iter([60, 72, 68, 65]), t, logs)
    assert pacer.before_answer() == 60  # start of session, no rest
    t.now = 5 * 3600  # five hours of answers later
    assert pacer.before_answer() == 68
    assert t.sleeps == [3600, 60]  # one-hour rest, then one more minute to cool from 72
    assert "resting" in logs[0]
    assert pacer.before_answer() == 65  # new session started: no rest now
    assert t.sleeps == [3600, 60]


def test_unreadable_temperature_warns_once_and_keeps_rests() -> None:
    t, logs = FakeTime(), []
    pacer = make(iter([None] * 5), t, logs)
    assert pacer.before_answer() is None
    assert pacer.before_answer() is None
    assert sum("cannot read" in m for m in logs) == 1
    t.now = 5 * 3600
    pacer.before_answer()
    assert t.sleeps == [3600]


def test_real_gpu_temp_is_sane_or_none() -> None:
    temp = gpu_temp_c()  # None on machines without nvidia-smi
    assert temp is None or 0 < temp < 120
