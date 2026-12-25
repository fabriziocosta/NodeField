import multiprocessing as mp
import time
from concurrent.futures.process import BrokenProcessPool

import pytest

import nodefield.utils.parallel_utils as parallel_utils


def _sleep_and_return(job):
    delay, value = job
    time.sleep(delay)
    return value


def test_timed_parallel_map_terminates_running_workers():
    before = {process.pid for process in mp.active_children()}
    with pytest.raises(TimeoutError):
        parallel_utils._parallel_map(
            _sleep_and_return,
            [(2.0, 1), (2.0, 2)],
            max_workers=2,
            timeout_seconds=0.1,
            timeout_fallback_label="test work",
            fallback_on_timeout=False,
        )
    time.sleep(0.1)
    leaked = [
        process
        for process in mp.active_children()
        if process.pid not in before and process.is_alive()
    ]
    assert leaked == []


def test_timed_serial_map_uses_one_batch_deadline():
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        parallel_utils._parallel_map(
            _sleep_and_return,
            [(0.08, 1), (0.08, 2)],
            max_workers=1,
            timeout_seconds=0.12,
            timeout_fallback_label="serial test work",
            fallback_on_timeout=False,
        )
    assert time.monotonic() - started < 0.5


def test_timed_parallel_map_enforces_per_job_deadline():
    started = time.monotonic()
    with pytest.raises(TimeoutError, match="job exceeded 0.1s"):
        parallel_utils._parallel_map(
            _sleep_and_return,
            [(0.5, 1), (0.5, 2)],
            max_workers=2,
            timeout_seconds=2.0,
            per_job_timeout_seconds=0.1,
            timeout_fallback_label="per-job test work",
            fallback_on_timeout=False,
        )
    assert time.monotonic() - started < 0.5


def test_parallel_map_falls_back_to_threads_on_broken_process_pool(monkeypatch):
    calls = {"thread_used": False}

    class _BrokenProcessExecutor:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def map(self, func, jobs):
            raise BrokenProcessPool("process pool terminated")

    class _ThreadExecutor:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            calls["thread_used"] = True
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def map(self, func, jobs):
            return [func(job) for job in jobs]

    monkeypatch.setattr(parallel_utils, "ProcessPoolExecutor", _BrokenProcessExecutor)
    monkeypatch.setattr(parallel_utils, "ThreadPoolExecutor", _ThreadExecutor)

    result = parallel_utils._parallel_map(lambda x: x + 1, [1, 2, 3], max_workers=2, verbose=False)

    assert result == [2, 3, 4]
    assert calls["thread_used"] is True


def test_parallel_map_falls_back_to_threads_on_pickle_type_error(monkeypatch):
    calls = {"thread_used": False}

    class _PickleFailingProcessExecutor:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def map(self, func, jobs):
            raise TypeError("cannot pickle local object")

    class _ThreadExecutor:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            calls["thread_used"] = True
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def map(self, func, jobs):
            return [func(job) for job in jobs]

    monkeypatch.setattr(parallel_utils, "ProcessPoolExecutor", _PickleFailingProcessExecutor)
    monkeypatch.setattr(parallel_utils, "ThreadPoolExecutor", _ThreadExecutor)

    result = parallel_utils._parallel_map(lambda x: x * 2, [1, 2], max_workers=2, verbose=False)

    assert result == [2, 4]
    assert calls["thread_used"] is True


def test_parallel_map_does_not_mask_non_parallel_worker_errors(monkeypatch):
    calls = {"thread_used": False}

    class _FailingProcessExecutor:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def map(self, func, jobs):
            raise ValueError("worker failed")

    class _ThreadExecutor:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            calls["thread_used"] = True
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def map(self, func, jobs):
            return [func(job) for job in jobs]

    monkeypatch.setattr(parallel_utils, "ProcessPoolExecutor", _FailingProcessExecutor)
    monkeypatch.setattr(parallel_utils, "ThreadPoolExecutor", _ThreadExecutor)

    with pytest.raises(ValueError, match="worker failed"):
        parallel_utils._parallel_map(lambda x: x, [1, 2], max_workers=2, verbose=False)

    assert calls["thread_used"] is False
