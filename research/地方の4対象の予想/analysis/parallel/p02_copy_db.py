"""元DB（地方の nvdata.duckdb と、中央の jvdata.duckdb）の写しを、作業フォルダに作る。元DB は開かない（ファイルとして写すだけ）。

    p02_copy_db.py [--wait <分>]     # --wait を付けると、通知や取り込みが終わるのを、その分数まで待つ（毎晩の自動の起動で使う）

- 通知か取り込みが動いているときは、写さずに理由を出して終わる（途中の書き込みが混ざるのと、通知を遅らせるのを防ぐ）。終了コードは BUSY_CODE。
- 写しの前後で元DB の大きさと時刻が変わっていたら、書き込みと重なったとみて、できた写しを使わない。
- 元DB が、前に写したときから変わっていなければ、写し直さない。
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import places
import base
import common
import gate

#: 名前 → （元DB, 写しの置き場）。
SOURCES = {"地方": (base.PROJECT.parent / "nvdata-store" / "nvdata.duckdb", base.NV_COPY), "中央": (base.PROJECT.parent / "jvdata-store" / "jvdata.duckdb", places.JV_COPY)}
#: 動いていたら写さないプロセス（コマンドの行の形）。過去のオッズの取得（fetch-history）と記録（record-odds）は、元DB に書かないので止めない。
BUSY = {"発走前の通知": re.compile(r"notify\.py"), "元DB への取り込み": re.compile(r"[nj]vstore\S*\s+(sync|realtime|rt|fetch)(\s|$)")}
SPARE = 20e9
#: 通知や取り込みが動いていて写せなかったときの終了コード（失敗とは分ける。run.py が「今回は見送り」として終わる）。
BUSY_CODE = 3
POLL = 300


def commands() -> list[str]:
    """いま動いている python と取り込みの道具の、コマンドの行。"""
    script = "[Console]::OutputEncoding=[Text.Encoding]::UTF8; Get-CimInstance Win32_Process -Filter \"Name like 'python%' or Name like 'nvstore%' or Name like 'jvstore%'\" | ForEach-Object { $_.CommandLine }"
    done = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script], capture_output=True, stdin=subprocess.DEVNULL, check=True)
    return done.stdout.decode("utf-8", "replace").splitlines()


def reasons_to_wait(running: list[str], logs: list[str | None], now: datetime, journal: bool) -> list[str]:
    """写してはいけない理由（空なら写してよい）。``logs`` は通知の記録の最後の行、``journal`` は書き込み途中の印（.wal）があるか。"""
    out = [f"動いている: {name}" for name, shape in BUSY.items() if any(shape.search(line) for line in running)]
    if not gate.allowed_all(logs, now)[1]:
        out.append("今日の通知がまだ終わっていない")
    if journal:
        out.append("元DB に書き込み途中の印（.wal）がある")
    return out


def stamp(path: Path) -> tuple[int, int]:
    found = path.stat()
    return found.st_size, found.st_mtime_ns


def note_of(goal: Path) -> Path:
    """写したときの、元DB の大きさと時刻の控え。"""
    return goal.with_name(goal.name + ".元.json")


def unchanged(source: Path, goal: Path) -> bool:
    """元DB が、前に写したときのままか。"""
    note = note_of(goal)
    return goal.exists() and note.exists() and json.loads(note.read_text(encoding="utf-8")) == list(stamp(source))


def copy(source: Path, goal: Path) -> bool:
    """写したら真。元DB が前に写したときのままなら、何もしないで偽。"""
    if unchanged(source, goal):
        return False
    before, part = stamp(source), goal.with_suffix(".part")
    goal.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(goal.parent).free < before[0] + SPARE:
        raise SystemExit("ディスクの空きが足りないので、元DB を写しません")
    shutil.copyfile(source, part)
    if stamp(source) != before or part.stat().st_size != before[0]:
        part.unlink()
        raise SystemExit("写している間に元DB が書き換わったので、この写しは使いません。もう一度流してください")
    part.replace(goal)
    note_of(goal).write_text(json.dumps(before), encoding="utf-8")
    return True


def waiting_now() -> list[str]:
    now = datetime.now()
    logs = [gate.last_line(path) for path in gate.progress_logs(now)]
    return reasons_to_wait(commands(), logs, now, any(source.with_name(source.name + ".wal").exists() for source, _ in SOURCES.values()))


def minutes_to_wait(words: list[str]) -> int:
    return int(words[words.index("--wait") + 1]) if "--wait" in words else 0


def main() -> None:
    places.must_be_parallel()
    common.lower_priority()
    until = time.monotonic() + 60 * minutes_to_wait(sys.argv[1:])
    waiting = waiting_now()
    while waiting and time.monotonic() + POLL <= until:
        print(f"{datetime.now():%H:%M} 待ちます: {'・'.join(waiting)}", flush=True)
        time.sleep(POLL)
        waiting = waiting_now()
    if waiting:
        print("元DB を写しません。" + "・".join(waiting), flush=True)
        sys.exit(BUSY_CODE)
    for name, (source, goal) in SOURCES.items():
        started = time.perf_counter()
        copied = copy(source, goal)
        print(f"{name}の元DB の写し: {goal.stat().st_size / 1e9:.1f} GB（{f'写した・{time.perf_counter() - started:.0f} 秒' if copied else '前の写しのまま'}）", flush=True)


if __name__ == "__main__":
    main()
