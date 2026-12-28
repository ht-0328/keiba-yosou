"""別プロセスを時間の上限つきで動かし、時間切れのときは、そのプロセスが始めた子・孫まで止める。"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable, Sequence
from typing import Any

#: 止めたあとに、終わるのを待つ長さ（秒）。
_WAIT_AFTER_KILL = 10


def _kill_tree(process: subprocess.Popen) -> None:
    """Windows は taskkill で子・孫ごと止める。ほかは、そのプロセスだけを止める。"""
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, check=False)
        return
    process.kill()


class ProcessTreeRun:
    """``subprocess.run`` の代わりに ``ForecastRunner`` の ``run`` に渡す。``subprocess.run`` の timeout が止めるのは直接の子（uv）だけで、
    uv が始めた python は走り続ける（あとから記録を書く・作業フォルダの表を次のレースの計算と同時に書く）。ここは、時間切れのときに
    子・孫ごと止めてから ``subprocess.TimeoutExpired`` を投げる。"""

    def __init__(self, seconds: float, *, kill: Callable[[subprocess.Popen], None] = _kill_tree) -> None:
        self._seconds = seconds
        self._kill = kill

    def __call__(self, command: Sequence[str], **options: Any) -> subprocess.CompletedProcess:
        options.pop("check", None)
        process = subprocess.Popen(command, **options)  # noqa: S603 — 動かすのは、このリポジトリの決まったプログラム
        try:
            return subprocess.CompletedProcess(command, process.wait(timeout=self._seconds))
        except subprocess.TimeoutExpired:
            self._stop(process)
            raise

    def _stop(self, process: subprocess.Popen) -> None:
        self._kill(process)
        try:
            process.wait(timeout=_WAIT_AFTER_KILL)
        except subprocess.TimeoutExpired:
            process.kill()
