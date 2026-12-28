"""もう見た3期間の Board（backtest.Board）を、保存した土台の表から作る部品。並行記録と同じ形の入力なので、案の関数（candidates_live.py）をそのまま当てられる。"""

from __future__ import annotations

import backtest
import here  # noqa: F401
import pandas as pd
import seen_periods

SCORES = ["s1", "s2", "s3"]


def boards(minutes: int) -> dict[str, backtest.Board]:
    """期間 → Board（オッズの無いレースは代替）。"""
    rows, spare = seen_periods.horses(minutes), pd.read_parquet(seen_periods.WORK / f"spare-K{minutes}.parquet")
    seen_periods.read_opened()
    scores = rows.loc[rows["odds"].notna(), ["race_id", "horse_no", *SCORES]]
    return {period: backtest.board(minutes, period, rows[rows["period"] == period].drop(columns=SCORES), scores, spare, seen_periods.powers(minutes)) for period in seen_periods.PERIODS}


def settled(board: backtest.Board, bets: pd.DataFrame) -> pd.DataFrame:
    """1点ずつの精算（結果のあるレースだけ）。"""
    import money
    done = money.settle(bets[bets["race_id"].isin(set(board.book.payouts["race_id"]))], board.book)
    return done.assign(date=done["race_id"].map(board.races.set_index("race_id")["date"]))
