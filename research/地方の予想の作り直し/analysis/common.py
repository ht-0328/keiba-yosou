"""研究「地方の予想の作り直し」の共通の決めごと（置き場・期間の区切り・優先度を下げる部品）。

数値の出力はすべて Git 対象外の ``reports/地方の予想の作り直し/`` に書く。
"""

from __future__ import annotations

import ctypes
import os
import sys
from datetime import date
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
_ORIGINAL = PROJECT / "reports" / "地方の予想の作り直し"


def parallel_end() -> str | None:
    """並行記録（本番と並べて、新しい日の買い目を記録だけする仕組み）の計算なら、その終わりの日の次の日（YYYY-MM-DD）。ふだんの研究では None。

    環境変数 ``LOCAL4_PARALLEL`` で渡す。あるときだけ置き場を作業用の写しへ移し、研究の表と記録を上書きしないようにする。日付の形がおかしければ止まる。
    """
    text = os.environ.get("LOCAL4_PARALLEL", "")
    return date.fromisoformat(text).isoformat() if text else None


def live_run() -> bool:
    """本番の通知のための計算か（環境変数 ``LOCAL4_LIVE``）。並行記録と同じ道すじを、別の置き場（本番/作業）で動かす。"""
    return bool(os.environ.get("LOCAL4_LIVE", ""))


#: 並行記録の計算だけが使う、写しの置き場。本番の通知のための計算（``LOCAL4_LIVE``）は、並行記録の置き場と混ざらないように「本番/作業」を使う。
#: 環境変数 ``LOCAL4_LIVE_WORK`` は、本番の計算の段取りを、本番の表を壊さずに確かめるときだけ使う（本番/作業 の写しの場所。名前は「…/本番/作業」にする）。
PARALLEL_WORK = (Path(os.environ["LOCAL4_LIVE_WORK"]) if live_run() and os.environ.get("LOCAL4_LIVE_WORK")
                 else PROJECT / "reports" / "地方の4対象の予想" / ("本番" if live_run() else "並行記録") / "作業")
REPORTS = PARALLEL_WORK / "前の研究" if parallel_end() else _ORIGINAL
DATA = REPORTS / "data"
#: 見張り（gate.py）が読む一覧の置き場。並行記録の計算も通知のために止まるように、ここだけは移さない。
LOGS = _ORIGINAL / "logs"

#: 事実表の写し（1行 = 1頭の出走。``tools/共通/facts.py`` の列。発走前の通知が朝に作る写しを、この研究用に固定したもの）。
FACTS = DATA / "facts-20261226.parquet"
#: 特徴量の表（1行 = 1頭。オッズを使わない材料だけ）。
FEATURES = DATA / "features.parquet"

#: 期間の区切り（この研究を始める前に決めた。途中で動かさない）。
#: - 学ぶだけ: オッズを使わない予想は 2016 年から。発走前のオッズは 2024 年 1 月からしか無い。
#: - 作る期間（形・線・特徴量を選ぶ）: DEV_FROM 〜 VALID_FROM の前日。
#: - 選ぶ期間（候補どうしを比べて残すものを決める）: VALID_FROM 〜 TEST_FROM の前日。
#: - 最後の評価（1回だけ見る。ここを見て形や線を直さない）: TEST_FROM 〜。
DEV_FROM = "2024-01-01"
VALID_FROM = "2025-07-01"
TEST_FROM = "2026-04-01"
#: 現行の決まり（2026-12-17 に固定）も、だれも見ていない期間。最後の評価の中で別に出す。
FRESH_FROM = "2026-11-16"

#: Windows の優先度クラス「通常以下」。発走前の通知が動いている時間に計算を流すときに使う
#: （「バックグラウンド」の扱いはメモリを絞られて計算が進まないので使わない）。
_BELOW_NORMAL = 0x00004000


def lower_priority() -> None:
    """このプロセスの優先度を「通常以下」に下げ、見張り（gate.py）の一覧に足す（Windows だけ。失敗しても続ける）。

    優先度を下げるだけでは、発走前の通知の速報の取り込みが遅くなった（2026-12-27）。通知が動いている時間は、見張りを先に起動しておく。
    """
    if sys.platform != "win32" or live_run():          # 本番の通知のための計算は、通知そのものなので、下げない・見張りに止めさせない
        return
    register_gate()
    try:
        kernel = ctypes.windll.kernel32
        # 型を決めないと、自分を指す番号（-1）が 32 ビットに切られて、優先度が下がらないまま黙って失敗する（2026-12-28 に見つけた）
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), _BELOW_NORMAL)
    except OSError:
        pass


def full_speed() -> None:
    """このプロセスにかかる省電力の絞りを外す（Windows だけ。失敗しても続ける）。

    画面の裏で起動したプロセスは、Windows が省電力向けの遅いコアにまとめて回すことがある（2026-12-28。計算が何本も動いていると、1本が半コアぶんしか進まなかった）。
    通知が止まっている夜に、急ぐ計算で使う。通知が動いている時間は使わない（通知の計算と同じコアを取り合う）。
    """
    if sys.platform != "win32":
        return
    from ctypes import wintypes

    class Throttling(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    try:
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        state = Throttling(1, 1, 0)          # 実行速度の絞り（1）を「かけない」（0）と明示する
        kernel.SetProcessInformation(kernel.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state))
    except OSError:
        pass


def register_gate() -> None:
    """このプロセスの番号を、見張り（gate.py）の一覧に足す。通知が動いている間は、見張りがこのプロセスを一時停止する。"""
    import os

    LOGS.mkdir(parents=True, exist_ok=True)
    with open(LOGS / "gate-pids.txt", "a", encoding="utf-8") as handle:
        handle.write(f"{os.getpid()} {process_started(os.getpid())}\n")


def process_started(pid: int) -> int:
    """プロセスの開始時刻（Windows の時刻の数。取れなければ 0）。番号の使い回しで別のプロセスを取り違えないために使う。"""
    if sys.platform != "win32":
        return 0
    from ctypes import wintypes

    kernel = ctypes.windll.kernel32
    handle = kernel.OpenProcess(0x1000, False, pid)          # 問い合わせだけの権限
    if not handle:
        return 0
    try:
        created, exited, kernel_time, user_time = (wintypes.FILETIME() for _ in range(4))
        if not kernel.GetProcessTimes(handle, ctypes.byref(created), ctypes.byref(exited), ctypes.byref(kernel_time), ctypes.byref(user_time)):
            return 0
        return (created.dwHighDateTime << 32) | created.dwLowDateTime
    finally:
        kernel.CloseHandle(handle)


def table(headers: list[str], rows: list[list[object]]) -> str:
    """Markdown の表。"""
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def pct(value: float, digits: int = 1) -> str:
    return "－" if value != value else f"{value * 100:.{digits}f}%"
