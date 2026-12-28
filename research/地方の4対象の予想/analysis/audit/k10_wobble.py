"""報告「高知ファイナルの監査」の残りの数: 時期ごとの成績、学び直す日を変えたときの揺れ、67 レースでの揺れ、除外の馬の影響、売れ方の指数の決め直し。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/k10_wobble.py"
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import kochi_replay as replay  # noqa: E402
import backtest  # noqa: E402
import evaluate_final  # noqa: E402
import final_fit  # noqa: E402
import k06_price  # noqa: E402
import market  # noqa: E402
import money  # noqa: E402
import numpy as np  # noqa: E402
import odds  # noqa: E402
import pandas as pd  # noqa: E402
import pool_price  # noqa: E402

SPANS = {"作る": ("20200101", "20240701"), "選ぶ": ("20240701", "20260401"), "2024-07〜12": ("20240701", "20250101"), "2025-01〜09": ("20250101", "20251001"), "2025-10〜12": ("20251001", "20260101"),
         "2026-01〜03": ("20260101", "20260401"), "いちばん新しい6か月": ("20251001", "20260401")}


def per_race(bets: pd.DataFrame, book: money.Book) -> pd.DataFrame:
    return money.settle(bets, book).groupby("race_id").agg(stake=("stake", "sum"), paid=("paid", "sum"))


def show(title: str, races: pd.DataFrame) -> None:
    parts = {name: races[(races.index.str[:8] >= first) & (races.index.str[:8] < end)] for name, (first, end) in SPANS.items()}
    print(title, "・".join(f"{name} {part['paid'].sum() / part['stake'].sum():.1%}（{int((part['paid'] > 0).sum())}/{len(part)}）" for name, part in parts.items()), flush=True)


def dropped() -> set[str]:
    """14 分前に売られていたのに、材料の表に無い馬のいるレース。"""
    horses = odds.live(replay.here.TARGET, "作る＋選ぶ", 14)[0]
    table = pd.read_parquet(replay.here.table_file(), columns=["race_id", "horse_no"])
    both = horses[horses["win"] > 0].merge(table, on=["race_id", "horse_no"], how="left", indicator=True)
    return set(both.loc[both["_merge"] == "left_only", "race_id"])


def main() -> None:
    book = money.Book.read()
    races = per_race(replay.saved(), book)
    show("保存された買い目:", races)
    lost = dropped()
    show(f"除外の馬のいる {len(lost)} レースを除く:", races[~races.index.isin(lost)])
    rng = np.random.default_rng(1)
    for title, part in {"作る＋選ぶ": races, "選ぶ": races[races.index.str[:8] >= "20240701"]}.items():
        drawn = rng.integers(0, len(part), (20000, 67))
        rate = part["paid"].to_numpy()[drawn].sum(axis=1) / part["stake"].to_numpy()[drawn].sum(axis=1)
        print(f"{title}から 67 レースを引く: 5〜95% {np.quantile(rate, .05):.0%}〜{np.quantile(rate, .95):.0%}・100% 超 {(rate > 1).mean():.0%}")
    data = final_fit.Data((14,))
    rows, spare = market.finals(pd.read_parquet(replay.here.table_file()), 14), pd.read_parquet(replay.here.DATA / "scores-代替.parquet")
    for day in ("01-01", "04-01", "07-01", "10-01"):
        starts = sorted({"2020-01-01", *[f"{year}-{day}" for year in range(2020, 2027) if f"{year}-{day}" < replay.base.FINAL_FROM]})
        scores, _ = final_fit.walk(data, evaluate_final.NAMES, starts=starts)
        board = backtest.board(14, "作る＋選ぶ", rows, scores[14], spare, evaluate_final.powers_of(14))
        show(f"毎年 {day} に学び直す:", per_race(backtest.bet_table(board, backtest.decided(board)), book))
    kept, wins = json.loads((replay.here.DATA / "price-K14.json").read_text(encoding="utf-8")), k06_price.runner_rows(14)
    for year in ("2023", "2026"):
        for ticket in ("3連単", "馬連", "ワイド"):
            found = k06_price.races_of(wins[wins["race_id"].str[:4] < year], ticket)
            print(year, ticket, "決め直した指数", [round(float(value), 4) for value in pool_price.fit([found[race] for race in sorted(found)[-k06_price.LAST:]], ticket)], "保存", kept[year][ticket], flush=True)


if __name__ == "__main__":
    main()
