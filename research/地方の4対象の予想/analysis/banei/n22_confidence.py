"""推奨度（A・B・C）の決め方の候補を、成績の順に並ぶかで比べる。決めるのは「作る」、確かめは「選ぶ」。 n22_confidence.py

候補は、判断のときに分かっている値だけ。どれも「作る」の三分位で3つに分ける。
出力: reports/地方の4対象の予想/banei/08-推奨度の候補.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import runs
import backtest
import common
import money
from n21_plans import scored


def per_race(bets: pd.DataFrame, horses: pd.DataFrame) -> pd.DataFrame:
    bets = bets[bets["back"].notna()].assign(weighted=lambda t: t["p"] * t["ev"])
    race = bets.groupby("race_id").agg(date=("date", "first"), points=("p", "size"), kinds=("ticket", "nunique"), hit_chance=("p", "sum"), best=("ev", "max"), weighted=("weighted", "sum"), stake=("stake", "sum"), paid=("paid", "sum"))
    race["mean_ev"] = race["weighted"] / race["hit_chance"]
    race["edge"] = race["weighted"] / race["points"]
    top = horses.groupby("race_id").agg(top=("p", "max"), spread=("p", lambda p: float(-(p * np.log(p)).sum())))
    return race.join(top)


def main() -> None:
    common.lower_priority()
    table, horses, book = pd.read_parquet(runs.DATA / "cand-main-mix.parquet"), pd.read_parquet(runs.DATA / "main-mix-horses.parquet"), money.Book.read()
    parts = {period: per_race(scored(backtest.decisions(period, horses, table, book)[0], book, table), horses) for period in ("作る", "選ぶ")}
    rows = []
    for name in ("points", "kinds", "hit_chance", "best", "mean_ev", "edge", "top", "spread"):
        edges = np.unique(np.quantile(parts["作る"][name], [1 / 3, 2 / 3]))
        for period, race in parts.items():
            group = race.groupby(np.searchsorted(edges, race[name].to_numpy(), side="right"))
            out = group.agg(races=("stake", "size"), hit=("paid", lambda values: float((values > 0).mean())), stake=("stake", "sum"), paid=("paid", "sum"))
            rows += [{"候補": name, "線": [round(float(edge), 3) for edge in edges], "期間": period, "区分": int(at), "レース": int(row.races), "的中率": round(row.hit, 3), "回収率": round(row.paid / row.stake, 3)} for at, row in out.iterrows()]
    out = pd.DataFrame(rows)
    out.to_csv(runs.FOLDER / "08-推奨度の候補.csv", index=False, encoding="utf-8")
    print(out.to_string())


if __name__ == "__main__":
    main()
