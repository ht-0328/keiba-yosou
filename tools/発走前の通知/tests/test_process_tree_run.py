"""ProcessTreeRun（時間切れのときに子・孫まで止める）のテスト。本物の python を短く動かす。"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

from 発走前の通知.process_tree_run import ProcessTreeRun

#: 子を1つ始めて、その番号をファイルに書いてから眠る親。
_PARENT = ("import subprocess, sys, time, pathlib\n"
           "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
           "pathlib.Path(sys.argv[1]).write_text(str(child.pid))\n"
           "time.sleep(60)\n")


def _alive(pid: int) -> bool:
    listed = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, check=False).stdout   # 文字コードはコンソールのもの。番号だけを探す
    return str(pid).encode() in listed


def test_時間内に終われば_終了コードを返す() -> None:
    done = ProcessTreeRun(30)([sys.executable, "-c", "import sys; sys.exit(3)"], check=False)
    assert done.returncode == 3


@pytest.mark.skipif(sys.platform != "win32", reason="子・孫ごと止めるのは Windows の taskkill")
def test_時間切れなら_始めた子まで止めてから知らせる(tmp_path: Path) -> None:
    note = tmp_path / "子の番号.txt"
    with pytest.raises(subprocess.TimeoutExpired):
        ProcessTreeRun(4)([sys.executable, "-c", _PARENT, str(note)])
    child = int(note.read_text())
    for _ in range(20):                      # 止まるまで少し待つ
        if not _alive(child):
            break
        time.sleep(0.25)
    assert not _alive(child)
