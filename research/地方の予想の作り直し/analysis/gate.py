"""発走前の通知のじゃまをしないための見張り。通知が「待ち」の間だけ、この研究の計算を動かす。

    uv run python "research/地方の予想の作り直し/analysis/gate.py"

- 見るのは、中央と地方の通知の進み具合の記録（今日の分）。どちらも、最後の行が「HH:MM まで待ちます」で、その時刻まで MARGIN 秒より長くあるときだけ、計算を動かす。
- それ以外（速報の取り込み中・予想中・朝の準備中）は、計算を一時停止する（プロセスは残る。あとで続きから動く）。
- 今日の記録がまだ無い通知は、動いていないと見る。ただし朝の起動の時間帯（MORNING）は、記録が無くても止める（起動の直後の準備とぶつからないように）。
- 記録のある通知が全部その日の成績を投稿したら、あとは動かしたままにして終わる。
- 電源コードからの給電が切れて電池で動いている間も止める（電池だと通知の予想が約2倍遅くなり、計算を続けると30分ほどで電池も切れる）。
- 計算のプロセスは、logs/gate-pids.txt に書かれた番号（common.register_gate が書く）。この見張りが止めるのは、その番号のプロセスだけ。
"""

from __future__ import annotations

import ctypes
import re
import sys
import time
from datetime import datetime
from datetime import time as clock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402

MARGIN = 75          # 通知が動き出す何秒前に止めるか
POLL = 4
PIDS = common.LOGS / "gate-pids.txt"
STATE = common.LOGS / "gate.log"
#: 見る通知の記録の名前（地方・中央）。
NOTIFIERS = ("進み具合-地方", "進み具合")
#: 朝、通知が起動する時間帯（中央 08:30・地方 08:35）。
MORNING = (clock(8, 20), clock(8, 50))
WAIT = re.compile(r"(\d\d):(\d\d) まで(?:結果を)?待ちます")
_SUSPEND_RESUME = 0x0800


def progress_logs(now: datetime) -> list[Path]:
    folder = common.PROJECT / "reports" / "発走前の通知" / "logs"
    return [folder / f"{name}-{now:%Y-%m-%d}.log" for name in NOTIFIERS]


def last_line(path: Path) -> str | None:
    """記録の最後の行。記録が無ければ None、読めなければ空の文字列。"""
    if not path.exists():
        return None
    try:
        with open(path, "rb") as handle:
            handle.seek(0, 2)
            handle.seek(max(0, handle.tell() - 2000))
            lines = handle.read().decode("utf-8", "replace").strip().splitlines()
        return lines[-1] if lines else ""
    except OSError:
        return ""


def allowed(line: str, now: datetime) -> tuple[bool, bool]:
    """1つの通知について、(計算を動かしてよいか, 通知がその日の仕事を終えたか)。"""
    if "の成績: 投稿しました" in line or "予想するレースがありません" in line:          # その日の仕事を終えた（開催が無い日も）
        return True, True
    found = WAIT.search(line)
    if not found:
        return False, False
    target = now.replace(hour=int(found[1]), minute=int(found[2]), second=0, microsecond=0)
    return (target - now).total_seconds() > MARGIN, False


class _PowerStatus(ctypes.Structure):
    _fields_ = [("ac", ctypes.c_ubyte), ("flag", ctypes.c_ubyte), ("percent", ctypes.c_ubyte), ("system", ctypes.c_ubyte), ("life", ctypes.c_ulong), ("full", ctypes.c_ulong)]


def on_battery() -> bool:
    """電池だけで動いているか。電源の様子が分からないときは False（止めない）。"""
    status = _PowerStatus()
    return bool(ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status))) and status.ac == 0


def allowed_all(lines: list[str | None], now: datetime) -> tuple[bool, bool]:
    """全部の通知について、(計算を動かしてよいか, 見張りを終えてよいか)。``lines`` は通知ごとの最後の行（記録が無ければ None）。"""
    states = []
    for line in lines:
        if line is None:
            # 記録がまだ無い: 朝の起動の時間帯は止める。そのあとも無ければ、今日は動かない通知と見る
            states.append((not MORNING[0] <= now.time() < MORNING[1], now.time() >= MORNING[1]))
        else:
            states.append(allowed(line, now))
    return all(ok for ok, _ in states), all(done for _, done in states)


def pids() -> list[int]:
    """一覧のうち、いまも同じプロセスが生きている番号（開始時刻が登録のときと同じもの）。番号を別のプロセスが使い回していたら、触らない。"""
    try:
        lines = PIDS.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    alive = []
    for line in lines:
        parts = line.split()
        if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
            continue
        started = common.process_started(int(parts[0]))
        if started and started == int(parts[1]):
            alive.append(int(parts[0]))
    return alive


def switch(pid: int, run: bool) -> bool:
    kernel, nt = ctypes.windll.kernel32, ctypes.windll.ntdll
    handle = kernel.OpenProcess(_SUSPEND_RESUME, False, pid)
    if not handle:
        return False
    try:
        (nt.NtResumeProcess if run else nt.NtSuspendProcess)(handle)
    finally:
        kernel.CloseHandle(handle)
    return True


def note(text: str) -> None:
    with open(STATE, "a", encoding="utf-8") as handle:
        handle.write(f"{datetime.now():%H:%M:%S} {text}\n")


def main() -> None:
    # 始めるときに、一覧のプロセスの一時停止を解いて「動いている」にそろえる（前の見張りが止めたままでも、重ねて数えない）
    running: dict[int, bool] = {}
    for pid in pids():
        switch(pid, True)
        switch(pid, True)
        running[pid] = True
    note(f"見張りを始めます（対象 {sorted(running)}）")
    try:
        while True:
            now = datetime.now()
            ok, finished = allowed_all([last_line(path) for path in progress_logs(now)], now)
            ok = ok and not on_battery()
            for pid in pids():
                if running.get(pid) is ok:
                    continue
                # 一時停止は重ねて数えられるので、状態が変わるときに1回だけ切り替える
                if switch(pid, ok):
                    running[pid] = ok
                    note(f"{pid} を{'動かす' if ok else '止める'}")
            if finished and not on_battery():
                note("通知がその日の仕事を終えたので、見張りを終えます（計算は動かしたまま）")
                return
            time.sleep(POLL)
    except BaseException:
        for pid, state in running.items():
            if state:
                switch(pid, False)
        note("見張りが止まったので、計算を一時停止にしました")
        raise


if __name__ == "__main__":
    main()
