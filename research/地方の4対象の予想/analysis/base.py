"""研究「地方の4対象の予想」の共通の決めごと（置き場・対象の名前・期間の区切り）。

数値の出力はすべて Git 対象外の ``reports/地方の4対象の予想/`` に書く。前の研究「地方の予想の作り直し」の部品（見張り・優先度・時系列オッズの読み取り・券種ごとの強さ）は、そのまま読み込んで使う。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
OLD = PROJECT / "research" / "地方の予想の作り直し" / "analysis"
for folder in (OLD, PROJECT / "tools", Path(__file__).resolve().parent):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import common  # noqa: E402

if "pytest" not in sys.modules:
    # この研究の計算は、読み込んだだけで見張りの一覧に入れ、優先度を下げ、遅いコアへの押し込みを外す。
    # 通知が動く間は見張りが止めるので、速いコアを使っても通知とは取り合わない。登録し忘れた計算が、通知と同じコアを取り合うのも防ぐ。
    common.lower_priority()
    common.full_speed()

#: 並行記録（analysis/parallel/）の計算だけ、写しの置き場を使う（環境変数 LOCAL4_PARALLEL。common.parallel_end を見る）。
PARALLEL_END = common.parallel_end()
REPORTS = common.PARALLEL_WORK if PARALLEL_END else PROJECT / "reports" / "地方の4対象の予想"
DATA = REPORTS / "data"
#: 元DB の写し（2026-12-27 夜に作った、この研究用のもの）。元DB そのものは開かない。
#: 本番の通知のための計算（LOCAL4_LIVE）だけは、地方の元DB そのものを読み取り専用で開く（通知の予想の段は、取り込みが終わってから動くので、取り込みとぶつからない。
#: その日の出馬表・馬体重・前のレースの結果は、元DB にしか無い）。
#: 環境変数 LOCAL4_LIVE_DB は、通知が動いている時間に、過去のレースで確かめるときだけ使う（元DB の代わりに読む写しの場所。通知の取り込みを止めないため）。
NV_COPY = Path(os.environ.get("LOCAL4_LIVE_DB") or PROJECT.parent / "nvdata-store" / "nvdata.duckdb") if common.live_run() else common.DATA / "nvdata-copy.duckdb"

GRADED, KOCHI_FINAL, BANEI, SOUTH, OTHER = "交流重賞", "高知ファイナル", "ばんえい", "南関東", "対象外"
#: 4対象。前から順に見て、最初に当てはまったものに入れる（どのレースも1つだけ。二重に数えない）。
TARGETS = (GRADED, KOCHI_FINAL, BANEI, SOUTH)
#: 全レースで買い目を出す対象と、選んで買う対象。
ALWAYS, SELECTED = (GRADED, KOCHI_FINAL), (BANEI, SOUTH)

#: 期間の区切り（結果を見る前に、2026-12-28 に決めた。動かさない）。(初日, 最終日の次の日)
#: - 「作る」で形と線を決め、「選ぶ」で候補どうしを比べる。レースの少ない交流重賞と高知ファイナルは、「作る」を 2020 年からにする。
#: - 「最後」は、4対象の方式と線を全部決めて記録したあとに、1回だけ数える（final_gate.py を通す）。
#: - 高知ファイナルとばんえいの今の方式は、2026-11-22〜23 までの成績を見て作られている。その日までは「未使用」と呼ばない。
PERIODS = {
    GRADED: {"作る": ("2020-01-01", "2024-07-01"), "選ぶ": ("2024-07-01", "2026-04-01"), "最後": ("2026-04-01", "2026-12-28")},
    KOCHI_FINAL: {"作る": ("2020-01-01", "2024-07-01"), "選ぶ": ("2024-07-01", "2026-04-01"), "最後": ("2026-04-01", "2026-12-28")},
    BANEI: {"作る": ("2024-01-01", "2025-07-01"), "選ぶ": ("2025-07-01", "2026-04-01"), "最後": ("2026-04-01", "2026-12-28")},
    SOUTH: {"作る": ("2024-07-01", "2025-07-01"), "選ぶ": ("2025-07-01", "2026-04-01"), "最後": ("2026-04-01", "2026-12-28")},
}
if PARALLEL_END:
    # 並行記録では、決めた方式を「最後」のあとの日にも同じ道すじで当てる。動かすのは「最後」の終わりだけ
    PERIODS = {target: spans | {"最後": (spans["最後"][0], PARALLEL_END)} for target, spans in PERIODS.items()}
#: 今の方式も含めて、だれも成績を見ていない期間の初日。「最後」の中で別に出す。
UNSEEN_FROM = {GRADED: "2026-04-01", KOCHI_FINAL: "2026-11-23", BANEI: "2026-11-24", SOUTH: "2026-04-01"}
FINAL_FROM = "2026-04-01"

#: 券種（9つ）。枠連・枠単の a・b は枠番、ほかは馬番。
TICKETS = ("単勝", "複勝", "枠連", "枠単", "馬連", "馬単", "ワイド", "3連複", "3連単")
UNORDERED = ("枠連", "馬連", "ワイド", "3連複")
FRAME_TICKETS = ("枠連", "枠単")
#: 券種ごとの頭数（組の馬または枠の数）。
SIZE = {"単勝": 1, "複勝": 1, "枠連": 2, "枠単": 2, "馬連": 2, "馬単": 2, "ワイド": 2, "3連複": 3, "3連単": 3}


#: 買う時刻（発走の何分前に発表されたオッズを使うか）。発表が届くまで約 4 分かかるので、発走 10 分前・8 分前に始める通知が使える分は、それぞれ 14 分前・12 分前。
MAIN_MINUTES, LATE_MINUTES = 14, 12
#: 断面がこれより古い（求めた時刻より、さらに何分も前の）レースは「オッズが古い」とし、買う時刻のオッズが無いものとして扱う。
STALE_MINUTES = 20


def period_of(target: str, date: str) -> str:
    """その対象の中での期間の名前（どれにも入らなければ「前」）。"""
    for name, (first, end) in PERIODS[target].items():
        if first <= date < end:
            return name
    return "前"
