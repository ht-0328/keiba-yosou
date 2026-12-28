"""いま動いている、この研究の計算（見張りの一覧にあるもの）に、「通常以下」の優先度と、遅いコアへの押し込みの解除をかける。

    uv run python "research/地方の4対象の予想/analysis/speed_up.py"

触るのは見張りの一覧にあって、開始時刻も登録のときと同じプロセスだけ（通知やほかのセッションのプロセスには触らない）。
"""

from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import base  # noqa: E402, F401
import gate  # noqa: E402

BELOW_NORMAL, SET_INFORMATION, POWER_THROTTLING = 0x4000, 0x0200, 4


class Throttling(ctypes.Structure):
    _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]


def fix(pid: int) -> bool:
    kernel = ctypes.windll.kernel32
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(SET_INFORMATION, False, pid)
    if not handle:
        return False
    state = Throttling(1, 1, 0)
    done = bool(kernel.SetPriorityClass(handle, BELOW_NORMAL)) and bool(kernel.SetProcessInformation(handle, POWER_THROTTLING, ctypes.byref(state), ctypes.sizeof(state)))
    kernel.CloseHandle(handle)
    return done


if __name__ == "__main__":
    print({pid: fix(pid) for pid in gate.pids()})
