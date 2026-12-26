"""Suppress one known native HiGHS debug print without hiding solver diagnostics."""

from contextlib import contextmanager
import ctypes
import os
import tempfile
from threading import RLock

# File descriptor redirection is process-wide. Serialize it within a process;
# independent decoder worker processes still run in parallel.
_LOCK = RLock()
HIGHS_DEBUG_LINE = b"HighsMipSolverData::transformNewIntegerFeasibleSolution tmpSolver.run();"


def _flush():
    try:
        ctypes.CDLL(None).fflush(None)
    except AttributeError:  # Windows CRT
        ctypes.CDLL("msvcrt").fflush(None)


@contextmanager
def filter_highs_output():
    """Drop only the exact unwanted native stdout line, replay everything else."""
    with _LOCK, tempfile.TemporaryFile() as output:
        try:
            saved = os.dup(1)
        except OSError:
            # A detached process can have no stdout descriptor.
            yield
            return
        try:
            _flush()
            os.dup2(output.fileno(), 1)
            yield
        finally:
            try:
                _flush()
            finally:
                os.dup2(saved, 1)
                os.close(saved)
            output.seek(0)
            for line in output:
                if line.strip() != HIGHS_DEBUG_LINE:
                    os.write(1, line)
