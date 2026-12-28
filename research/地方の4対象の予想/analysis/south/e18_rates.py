"""購入率の比べ: 5・10・15・20・25・30・40・50% と今の形を、作る・選ぶ・最後 の3期間で別々に数える。レースの並べ方も替えて比べる。

    python e18_rates.py            # 出力は south/data/seen/rates.csv・orders.csv・random.csv（表にまとめるのは e27_tables.py）

- 線は「作る」で決め、そのまま「選ぶ」「最後」に当てる。
- 並べ方が効いているかは2つで見る。(1) 同じ数のレースをくじで選んだとき（1,000 回）と比べて、どの位置に来るか。(2) 点の高いレースほど、運を除いた見積もりも高いか（順位の相関）。
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import setup  # noqa: F401  置き場の準備（共通部品を読み込めるようにする）

import common
import orders
import outcomes
import rates
import seen

ROUNDS = 1000
ALL = "今の形"


def race_table(rows: pd.DataFrame) -> pd.DataFrame:
    """レースごとの買った額・払戻・運を除いた払戻。"""
    some = rows[rows["stake"] > 0]
    fair = (some["mix"] * some["final"] * some["stake"]).fillna(some["stake"] * some["back"])
    return some.assign(paid=some["back"] * some["stake"], fair=fair).groupby("race_id").agg(period=("period", "first"), stake=("stake", "sum"), paid=("paid", "sum"), fair=("fair", "sum"))


def by_lot(races: pd.DataFrame, count: int, dice: np.random.Generator) -> np.ndarray:
    """くじで ``count`` レースを選んだときの回収率（ROUNDS 回）。"""
    stake, paid = races["stake"].to_numpy(), races["paid"].to_numpy()
    picks = np.argsort(dice.random((ROUNDS, len(races))), axis=1)[:, :count]
    return paid[picks].sum(axis=1) / stake[picks].sum(axis=1)


def one_order(offset: int, order: orders.Order, facts: pd.DataFrame) -> tuple[list[dict], dict]:
    picks = order.picks(orders.table(offset)[orders.SEEN])
    scores = order.score(picks, facts).dropna()
    rows = rates.with_score(rates.outcome_rows(offset, picks), scores).dropna(subset=["score"])
    levels, out = {**{f"{rate:.0%}": line for rate, line in rates.lines(scores).items()}, ALL: -np.inf}, []
    for level, line in levels.items():
        for period in seen.NAMES:
            out.append({"分前": offset, "並べ方": order.name, "購入率の目標": level, "線": line, "期間": period, **rates.stats(rows[rows["score"] >= line], period)})
    races = race_table(rows).join(scores.rename("score"))
    links = {"分前": offset, "並べ方": order.name}
    for period, some in races.groupby("period"):
        links |= {f"{period}: 運を除いた見積もりとの相関": some["score"].corr(some["fair"] / some["stake"], method="spearman"), f"{period}: 実際の回収との相関": some["score"].corr(some["paid"] / some["stake"], method="spearman")}
    return out, links


def lottery(offset: int, table: pd.DataFrame) -> list[dict]:
    """今の並べ方で選んだ数と同じ数のレースを、今の買うレースの中からくじで選んだときの広がりと、実際の位置。"""
    races, dice, out = race_table(rates.outcome_rows(offset, orders.now_picks(orders.table(offset)[orders.SEEN]))), np.random.default_rng(1228), []
    for (level, period), some in table[table["並べ方"] == orders.NOW.name].groupby(["購入率の目標", "期間"], sort=False):
        if level == ALL:
            continue
        got, row = by_lot(races[races["period"] == period], int(some["レース"].iloc[0]), dice), some.iloc[0]
        out.append({"分前": offset, "購入率の目標": level, "期間": period, "レース": row["レース"], "回収率": row["回収率"], "くじの真ん中": np.median(got), "くじの下": np.quantile(got, 0.05), "くじの上": np.quantile(got, 0.95), "位置": float((got < row["回収率"]).mean())})
    return out


def main() -> None:
    common.lower_priority()
    cells, links, lots = [], [], []
    for offset in (14, 12):
        facts, mine = orders.race_facts(offset), []
        for order in orders.ORDERS:
            found, link = one_order(offset, order, facts)
            mine += found
            links.append(link)
            print(f"K{offset} {order.name}", flush=True)
        lots += lottery(offset, pd.DataFrame(mine))
        cells += mine
    pd.DataFrame(cells).to_csv(seen.FOLDER / "rates.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(links).to_csv(seen.FOLDER / "orders.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(lots).to_csv(seen.FOLDER / "random.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    sys.exit(main())
