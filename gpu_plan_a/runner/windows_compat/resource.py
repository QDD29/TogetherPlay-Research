"""Windows subset of resource used by the packaged verification commands.

The package's Linux call sites divide ru_maxrss by 1024 to get MiB.
Windows PeakWorkingSetSize is a peak RSS in bytes, so return KiB here.
"""

import sys
from types import SimpleNamespace

import psutil

if sys.platform != "win32":
    raise ImportError("Use the standard-library resource module on Unix")

RUSAGE_SELF = 0


def getrusage(who):
    if who != RUSAGE_SELF:
        raise ValueError("Only RUSAGE_SELF is supported")
    memory = psutil.Process().memory_info()
    return SimpleNamespace(ru_maxrss=memory.peak_wset / 1024)
