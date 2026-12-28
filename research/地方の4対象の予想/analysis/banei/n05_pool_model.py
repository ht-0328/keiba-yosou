"""「世間は組の券種をどう買うか」を、2019〜2023 年の確定オッズだけで学ぶ（data/pool-<券種>.txt）。

2023 年を確かめに使い、強い順に抜く素直な形とのずれを比べてから、全部の年で学び直す。
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

import runs
import base
import common
import market
import odds
import tickets


def shares(final_win: pd.DataFrame) -> dict[str, np.ndarray]:
    out = {}
    for race_id, part in final_win.groupby("race_id", sort=False):
        value = np.zeros(20)
        value[part["a"].to_numpy()] = 1 / part["odds"].to_numpy()
        out[race_id] = value / value.sum()
    return out


def main() -> None:
    common.lower_priority()
    first, end = "2019-01-01", base.PERIODS[base.BANEI]["作る"][0]
    races = odds.races(base.BANEI, "前")
    races = races[(races["date"] >= first) & (races["date"] < end)]
    share = shares(odds.final("単勝", base.BANEI, "前"))
    share = {race: share[race] for race in races["race_id"] if race in share and (share[race] > 0).sum() >= 5}
    parts = []
    for race, value in share.items():
        numbers = np.flatnonzero(value)
        table = tickets.probabilities(market.harville(value[numbers]), numbers, np.ones(len(numbers), dtype=int), sold=("馬連", "馬単", "ワイド", "3連複", "3連単"))
        parts.append(table.assign(race_id=race, heads=len(numbers)))
    table = pd.concat(parts, ignore_index=True).rename(columns={"p": "h"})
    print("組", len(table), flush=True)
    for ticket in ("馬連", "馬単", "ワイド", "3連複", "3連単"):
        real = odds.final(ticket, base.BANEI, "前")
        part = table[table["ticket"] == ticket].merge(real, on=["race_id", "a", "b", "c"])
        back = 1 / part["odds"]
        part["share"] = back / back.groupby(part["race_id"]).transform("sum")
        x, y = market.inputs(part, share, ticket), np.log(part["share"].to_numpy())
        late = (part["race_id"].str[:4] == "2023").to_numpy()
        rng = np.random.default_rng(0)

        def fit(rows: np.ndarray) -> lgb.Booster:
            rows = rng.choice(rows, min(len(rows), 1_000_000), replace=False)
            return lgb.train(market.PARAMS, lgb.Dataset(x.iloc[rows], y[rows]), num_boost_round=market.TREES)

        guess = fit(np.flatnonzero(~late)).predict(x[late])
        plain = np.log(part["h"].to_numpy()[late] / market.WINNERS.get(ticket, 1))
        print(ticket, "2023 年の割合とのずれの中央: 素直な形", round(float(np.median(np.abs(plain - y[late]))), 3), "学んだ形", round(float(np.median(np.abs(guess - y[late]))), 3), flush=True)
        market.save(fit(np.arange(len(part))), runs.DATA / f"pool-{ticket}.txt")


if __name__ == "__main__":
    main()
