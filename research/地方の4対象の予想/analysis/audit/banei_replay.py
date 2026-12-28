"""ばんえいの監査の共通部品: ばんえいの部品の読み込みと、作り直した表から買い目を作るところ。"""

from __future__ import annotations

import sys
from pathlib import Path

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ANALYSIS / "banei"), str(ANALYSIS), str(Path(__file__).resolve().parent)]

import runs  # noqa: E402
import ability  # noqa: E402
import backtest  # noqa: E402
import base  # noqa: E402
import decision  # noqa: E402
import money  # noqa: E402
import n06_stage2  # noqa: E402
import n07_candidates  # noqa: E402
import n12_blend  # noqa: E402
import pandas as pd  # noqa: E402
import stage2  # noqa: E402

SEEDS, MINUTES = [1, 2, 3, 4], 14
PERIODS = ("作る", "選ぶ")


def saved(minutes: int = MINUTES) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(base.DATA / f"bets-{base.BANEI}-{period}-K{minutes}.parquet") for period in PERIODS], ignore_index=True)


def month_tables(table: pd.DataFrame, month: str, minutes: int, period: str = "作る＋選ぶ") -> tuple[pd.DataFrame, pd.DataFrame]:
    """1か月分の（馬の表, 混ぜた組の表）。``pipeline.tables`` と同じ作りを、その月だけで行う。"""
    dark = table.assign(now=0.0, place_gap=0.0, move=0.0)
    months = table["date"].dt.strftime("%Y-%m")
    seen, blind = [stage2.Stage2(flag).fit(some[months < month]).apply(some[months == month]) for some, flag in ((table, False), (dark, True))]
    blind["m"] = ability.softmax(blind["crowd"].to_numpy(), ability.starts_of(blind["race_id"].to_numpy()))
    parts = [n07_candidates.build(some[n06_stage2.KEEP], minutes, period) for some in (seen, blind)]
    return seen, n12_blend.blend(*parts)


def bets_of(horses: pd.DataFrame, table: pd.DataFrame, book: money.Book) -> pd.DataFrame:
    return decision.bet_table([one for period in PERIODS for one in backtest.decisions(period, horses, table, book)[0]])
