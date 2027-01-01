"""このプロセスにかかる省電力の絞りを外す（Windows だけ）。"""

from __future__ import annotations

import ctypes
import sys

#: 実行速度の絞りを指す番号（ProcessPowerThrottling）と、その絞りの旗。
_POWER_THROTTLING, _EXECUTION_SPEED = 4, 1


class Throttling(ctypes.Structure):
    """Windows に渡す、絞りの指定（版・どの絞りを指定するか・かけるかどうか）。"""

    _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]


def full_speed() -> None:
    """画面の裏で起動したプロセスは、Windows が遅いコアにまとめて回すことがある。重い計算の入口の最初で呼ぶ（失敗しても続ける）。

    通知が動いている時間には使わない（通知の計算と同じコアを取り合う）。
    """
    if sys.platform != "win32":
        return
    try:
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
        state = Throttling(1, _EXECUTION_SPEED, 0)
        kernel.SetProcessInformation(kernel.GetCurrentProcess(), _POWER_THROTTLING, ctypes.byref(state), ctypes.sizeof(state))
    except OSError:
        pass
