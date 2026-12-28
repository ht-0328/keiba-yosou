"""並行記録の置き場と、守りの確かめ。このフォルダのどのファイルも、最初にこれを読み込む。

並行記録 = 決めた方式を、本番の通知・購入とは別に、2026-12-28 以後のレースへ当てて記録だけする仕組み。馬券は買わない・投稿もしない。
計算は環境変数 LOCAL4_PARALLEL（終わりの日の次の日）を渡した別のプロセスで動かし、研究の表の写し（作業/）だけを読み書きする。
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE.parent, HERE):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import base  # noqa: E402
import common  # noqa: E402
import final_gate  # noqa: E402

#: 記録の初日（最後の評価の期間のすぐあと。これより前の日の買い目は台帳に入れない）。
START = "2026-12-28"
WORK = common.PARALLEL_WORK
OUT = WORK.parent
DECISIONS = WORK / "判断"
#: 中央の元DB の写し（地方の写しは base.NV_COPY）と、結果がまだそろっていない開催日の一覧（p03 が書く）。
JV_COPY = common.DATA / "jvdata-copy.duckdb"
PENDING = WORK / "結果待ちの日.json"
#: 本物の研究の置き場（写しの元。ここには書かない）。
ORIGINAL = base.PROJECT / "reports" / "地方の4対象の予想"
ORIGINAL_OLD = base.PROJECT / "reports" / "地方の予想の作り直し"
#: 決めた方式の名前と、買う時刻（発走の何分前に発表されたオッズか）。
MAIN_METHOD = "決めた方式"
#: 今の方式（本番の通知が実際に出した買い目）の、台帳での名前。
CURRENT_METHOD = "今の方式（実際の通知）"
MINUTES = (base.MAIN_MINUTES, base.LATE_MINUTES)


def must_be_parallel() -> str:
    """並行記録の計算として起動されているかを確かめ、終わりの日の次の日を返す。環境変数を忘れて、研究の表を上書きするのを防ぐ。"""
    if not base.PARALLEL_END or base.REPORTS != WORK:
        raise SystemExit("環境変数 LOCAL4_PARALLEL が要ります（run.py から流してください）")
    return base.PARALLEL_END


def opened(target: str, folder: Path = ORIGINAL / "最後の評価") -> bool:
    """本物の最後の評価が、もう済んでいる対象か（本物の記録は読むだけ）。"""
    log = folder / "開けた記録.csv"
    return log.exists() and any(line.split(",")[1] == target for line in log.read_text(encoding="utf-8").splitlines() if line)


def unfinished(reports: Path = ORIGINAL) -> list[str]:
    """本物の最後の評価が、まだ終わっていない対象（門を開けていないか、買い目の表がまだ出来ていない）。"""
    return [target for target in base.TARGETS if not opened(target, reports / "最後の評価") or not (reports / "data" / f"bets-{target}-最後-K{base.MAIN_MINUTES}.parquet").exists()]


def open_copy(target: str) -> None:
    """作業の写しの中の門を開ける。本物の最後の評価がまだの対象は、先にのぞかないように止める。"""
    must_be_parallel()
    if not opened(target):
        raise SystemExit(f"{target} の最後の評価がまだなので、並行記録も始めません")
    final_gate.open_once(target, "並行記録", again=True)
