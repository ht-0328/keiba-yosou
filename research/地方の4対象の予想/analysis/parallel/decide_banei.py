"""ばんえいの判断を、決めた方式と同じ道すじで作る（banei/evaluate_final.py の、成績を数える前まで）。

1段目（四半期ごとに学び直す・種4つ）→ 2段目（月ごと）→ 組の表 → strategy.decide。
前からある候補「期待値の線を 0.10 上げる」も、同じ予想から別の方式の名前で残す（「選ぶ」の期間を見たあとに出た案なので、採らずに並べて見る）。
改善の候補（banei/candidates_live.py）があれば、同じ入力（decided と同じ引数）から、別の方式の名前で記録する。
"""

from __future__ import annotations

import sys
from dataclasses import replace

import places
import arrived_mode
import live_candidates
import record_files

FOLDER = places.HERE.parent / "banei"
sys.path.insert(0, str(FOLDER))

import runs  # noqa: E402, F401
import backtest  # noqa: E402
import banei_ability  # noqa: E402
import base  # noqa: E402
import common  # noqa: E402
import decision  # noqa: E402
import evaluate_final as last  # noqa: E402
import money  # noqa: E402
import n03_features  # noqa: E402
import pandas as pd  # noqa: E402
import pipeline  # noqa: E402
import strategy  # noqa: E402

RAISED = "期待値の線を0.10上げる"
STEP = 0.10
#: 2段目は月ごとに「その月より前の全部」で学ぶので、当てる月を新しい月だけにしても、答えは変わらない（計算だけが短くなる）。
MONTH = places.START[:7]
Backup = tuple[pd.DataFrame, pd.DataFrame]


def raised(plan: strategy.Plan, step: float = STEP) -> strategy.Plan:
    """どの券種も、期待値の下限だけを ``step`` 上げた形。"""
    return replace(plan, tickets={ticket: (floor, round(line + step, 4), most) for ticket, (floor, line, most) in plan.tickets.items()})


def decided(minutes: int, horses: pd.DataFrame, table: pd.DataFrame, book: money.Book, backup: Backup) -> tuple[list[decision.Decision], dict[str, str]]:
    """決めた方式の（判断, 作れなかったレース → 理由）。``horses`` は馬の表、``table`` は組の表、``backup`` はオッズが古いか無いレースに使う（馬の表, 組の表）。"""
    return backtest.decisions("最後", horses, table, book, strategy.PLAN, backup=backup)


def raised_line(minutes: int, horses: pd.DataFrame, table: pd.DataFrame, book: money.Book, backup: Backup) -> tuple[list[decision.Decision], dict[str, str]]:
    """前からある候補: 期待値の線を 0.10 上げる。"""
    return backtest.decisions("最後", horses, table, book, raised(strategy.PLAN), backup=backup)


def decide_arrived(mode: arrived_mode.ArrivedMode) -> None:
    """届いた分の版。1段目の予想は当日のオッズを使わないので、決めた方式の段が作ったものを、そのまま使う。2段目は、判断する月だけを当てる。"""
    mode.install()
    backup, book = pipeline.blind_backup("最後", last.SEEDS, mode.month), money.Book.read()
    live, failed = live_candidates.load(FOLDER, (places.MAIN_METHOD, places.CURRENT_METHOD, RAISED))
    horses, table = pipeline.tables("最後", mode.model, last.SEEDS, mode.month)[last.FORM]
    mode.save(places.MAIN_METHOD, *decided(mode.model, horses, table, book, backup))
    mode.save(RAISED, *raised_line(mode.model, horses, table, book, backup))
    failed |= live_candidates.record(base.BANEI, mode.model, live, (horses, table, book, backup), mode.save_as)
    live_candidates.note(mode.name, failed)


def main() -> None:
    places.open_copy(base.BANEI)
    common.lower_priority()
    mode = arrived_mode.ArrivedMode.read(sys.argv[1:], base.BANEI)
    if mode:
        return decide_arrived(mode)
    record_files.clear(base.BANEI, keep=places.CURRENT_METHOD)
    n03_features.make("最後")
    for seed in last.SEEDS:
        print(f"種 {seed}: 新しい馬 {banei_ability.extend(seed):,}", flush=True)
    backup, book = pipeline.blind_backup("最後", last.SEEDS, MONTH), money.Book.read()
    live, failed = live_candidates.load(FOLDER, (places.MAIN_METHOD, places.CURRENT_METHOD, RAISED))
    for minutes in places.MINUTES:
        horses, table = pipeline.tables("最後", minutes, last.SEEDS, MONTH)[last.FORM]
        record_files.save(places.MAIN_METHOD, base.BANEI, minutes, *decided(minutes, horses, table, book, backup))
        record_files.save(RAISED, base.BANEI, minutes, *raised_line(minutes, horses, table, book, backup))
        failed |= live_candidates.record(base.BANEI, minutes, live, (horses, table, book, backup))
    live_candidates.note(base.BANEI, failed)


if __name__ == "__main__":
    main()
