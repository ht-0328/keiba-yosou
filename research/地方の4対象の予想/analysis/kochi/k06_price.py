"""締め切り後のオッズの見積もり（pool_price.py）の指数を、年ごとに、その年より前のファイナルだけで決める。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/kochi/k06_price.py" 10 [8]

入力の単勝は、その時刻のオッズがあるレースはその値、無いレースは確定オッズ。答えは、その券種の確定オッズ。直近の 160 レースで決める。
出力は data/price-K<K>.json（年 → 券種 → 指数3つ）と、見積もりのずれの確かめ kochi/06-オッズの見積もり.md。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import here  # noqa: E402
import base  # noqa: E402
import common  # noqa: E402
import market  # noqa: E402
import numpy as np  # noqa: E402
import odds  # noqa: E402
import pandas as pd  # noqa: E402
import pool_price  # noqa: E402

TICKETS = ("馬連", "馬単", "ワイド", "3連複", "3連単")
LAST = 160


def runner_rows(minutes: int) -> pd.DataFrame:
    """2019 年（確定オッズ）と、作る＋選ぶの期間の、馬ごとの単勝オッズ。"""
    early = pd.read_parquet(here.table_file(), columns=["race_id", "race_date", "horse_no", "win_odds", "is_target"])
    early = early[early["is_target"] & (early["race_date"] >= "2019-01-01") & (early["race_date"] < here.MAKE_FROM) & (early["win_odds"] > 0)]
    now = market.runner_odds(minutes)
    return pd.concat([early.rename(columns={"win_odds": "win"})[["race_id", "horse_no", "win"]], now[["race_id", "horse_no", "win"]]], ignore_index=True).sort_values(["race_id", "horse_no"])


def races_of(rows: pd.DataFrame, ticket: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    final = pd.read_parquet(base.DATA / f"final-{ticket}.parquet", filters=[("race_id", "in", list(rows["race_id"].unique()))])
    parts = dict(tuple(final.groupby("race_id")))
    out = {}
    for race, part in rows.groupby("race_id"):
        if race in parts:
            share = 1.0 / part["win"].to_numpy()
            out[race] = (share / share.sum(), pool_price.final_share(part["horse_no"].to_numpy(), parts[race], ticket))
    return out


def error(races: dict[str, tuple[np.ndarray, np.ndarray]], names: list[str], power: np.ndarray) -> float:
    """見積もった割合と実際の割合の、|log 比| の、割合で重みを付けた平均。"""
    values = []
    for race in names:
        win, share = races[race]
        table = pool_price.collapse(pool_price.order_share(win, power), "3連単") if share.ndim == 3 and share[0, 1, 2] != share[1, 0, 2] else None
        if table is None:
            return float("nan")
        known = share > 0
        values.append(float((share[known] * np.abs(np.log(table[known] / table.sum() / share[known]))).sum()))
    return float(np.mean(values))


def main() -> None:
    common.lower_priority()
    for minutes in [int(value) for value in sys.argv[1:]] or [10]:
        rows, found = runner_rows(minutes), {}
        for ticket in TICKETS:
            races = races_of(rows, ticket)
            for year in range(2020, 2027):
                past = [race for race in sorted(races) if race[:4] < str(year)][-LAST:]
                found.setdefault(str(year), {})[ticket] = [round(float(value), 4) for value in pool_price.fit([races[race] for race in past], ticket)]
            print(minutes, ticket, {year: found[str(year)][ticket] for year in range(2020, 2027)}, flush=True)
            if ticket == "3連単":
                check = {year: error(races, [race for race in races if race[:4] == str(year)], np.array(found[str(year)][ticket])) for year in range(2020, 2027)}
                print("   3連単の見積もりのずれ（|log 比| の平均）:", {year: round(value, 3) for year, value in check.items()}, flush=True)
        (here.DATA / f"price-K{minutes}.json").write_text(json.dumps(found, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
