"""中央の発走前の通知が動いているかを見る（動いている間は、元DB を開かないため）。"""

from __future__ import annotations

import subprocess
from collections.abc import Callable

#: 通知の入口のファイル名と、地方の通知に付く引数。
_NOTIFY, _LOCAL = "notify.py", "--local"
#: 動いている python のコマンドラインを1行ずつ出す PowerShell の命令。
_LIST_COMMAND = "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ForEach-Object { $_.CommandLine }"


class NoticeWatch:
    """``command_lines`` は、動いている python のコマンドラインの並びを返す関数（テストでは偽物を渡す）。

    DuckDB は別のプロセスが開いている間は開けない。通知は発走10分前ちょうどに元DB を読むので、通知が動いている間に
    この道具が元DB を開くと、通知の取り込みが失敗する。地方の通知（``--local``）は地方の DB を使うので、見ない。
    """

    def __init__(self, command_lines: Callable[[], list[str]] | None = None) -> None:
        self._command_lines = command_lines or _python_command_lines

    def jra_running(self) -> bool:
        """中央の通知（``notify.py`` で、``--local`` の付かないもの）が動いていれば True。"""
        return any(_NOTIFY in line and _LOCAL not in line for line in self._command_lines())


def _python_command_lines() -> list[str]:
    """動いている python のコマンドライン。調べられなかったときは、動いているものとして扱えるように通知の名前を返す。"""
    try:
        done = subprocess.run(["powershell", "-NoProfile", "-Command", _LIST_COMMAND], capture_output=True, text=True, timeout=60, check=True)  # noqa: S603, S607
    except (OSError, subprocess.SubprocessError):
        return [_NOTIFY]
    return [line.strip() for line in done.stdout.splitlines() if line.strip()]
