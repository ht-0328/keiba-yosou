"""改善研究の土台の表を作る: 3期間の、買う時刻に見えていた馬と、決めた方式の点数（通常と代替）。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/kochi/k23_periods.py"

出力は data/改善/horses-K<K>.parquet と spare-K<K>.parquet（代替の点数。全レース）。決めた方式の買い目を作り直し、保存してある買い目（data/bets-高知ファイナル-*.parquet）と同じかも確かめる。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import here  # noqa: E402
import backtest  # noqa: E402
import base  # noqa: E402
import common  # noqa: E402
import evaluate_final as decided  # noqa: E402
import final_fit  # noqa: E402
import pandas as pd  # noqa: E402
import seen_periods  # noqa: E402

MINUTES = (14, 12)
BET = ["race_id", "ticket", "a", "b", "c", "stake", "kind", "confidence"]


def past(minutes: int, table: pd.DataFrame, data: final_fit.Data, scores: dict[int, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """作る・選ぶ（馬の表・決めた方式の点数・代替の点数）。年ごとに、それより前だけで学ぶ。

    保存してある点数（scores-本命-K<K>.parquet）は、あとから取れた「作る」の 7 レースの断面が入る前のものなので、同じ作りで学び直す。"""
    rows = pd.concat([decided.seen_horses(table, minutes, period) for period in ("作る", "選ぶ")], ignore_index=True)
    return rows, scores[minutes], decided.spare_scores(data, rows, final_fit.STARTS[:-1])


def last(minutes: int, table: pd.DataFrame, data: final_fit.Data, scores: dict[int, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """最後（evaluate_final.py と同じ道すじ）。"""
    rows = decided.seen_horses(table, minutes, "最後")
    return rows, scores[minutes], decided.spare_scores(data, rows, [here.FINAL_FROM])


def same_bets(minutes: int, period: str, rows: pd.DataFrame, scores: pd.DataFrame, spare: pd.DataFrame) -> int:
    """作り直した買い目と、保存してある買い目の違い（行の数）。"""
    board = backtest.board(minutes, period, rows, scores, spare, seen_periods.powers(minutes))
    made = backtest.bet_table(board, backtest.decided(board))[BET]
    saved = pd.read_parquet(base.DATA / f"bets-{here.TARGET}-{period}-K{minutes}.parquet")[BET]
    both = made.merge(saved, on=BET, how="outer", indicator=True)
    return int((both["_merge"] != "both").sum())


def main() -> None:
    common.lower_priority()
    seen_periods.read_opened()
    old, new = pd.read_parquet(here.table_file()), pd.read_parquet(here.table_file(seen_periods.END))
    first, data = final_fit.Data(MINUTES), final_fit.Data(MINUTES, "最後", seen_periods.END)
    (before, _), (scores, _) = final_fit.walk(first, decided.NAMES), final_fit.walk(data, decided.NAMES, starts=[here.FINAL_FROM])
    for minutes in MINUTES:
        parts = {"前": past(minutes, old, first, before), "最後": last(minutes, new, data, scores)}
        for period, name in (("作る", "前"), ("選ぶ", "前"), ("最後", "最後")):
            print(f"K{minutes}・{period}: 保存した買い目との違い {same_bets(minutes, period, *parts[name])} 行", flush=True)
        rows, own, spare = [pd.concat([parts["前"][at], parts["最後"][at]], ignore_index=True) for at in range(3)]
        rows = rows.merge(own, on=["race_id", "horse_no"], how="left")
        rows = rows.assign(period=seen_periods.period_of(rows["race_id"])).sort_values(["race_date", "race_id", "horse_no"]).reset_index(drop=True)
        rows.to_parquet(seen_periods.WORK / f"horses-K{minutes}.parquet", index=False, compression="zstd")
        spare.to_parquet(seen_periods.WORK / f"spare-K{minutes}.parquet", index=False)
        live = rows[rows["odds"].notna()]
        print(f"K{minutes}: {len(rows):,} 頭・オッズのあるレース {live.groupby('period')['race_id'].nunique().to_dict()}・無いレース {rows[rows['odds'].isna()].groupby('period')['race_id'].nunique().to_dict()}・点数の無い馬 {int(live['s1'].isna().sum())}", flush=True)


if __name__ == "__main__":
    main()
