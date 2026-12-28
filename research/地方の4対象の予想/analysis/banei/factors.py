"""2つの期間の回収率の差を、原因ごとに分ける部品（足し合わせると、差とちょうど同じになる）。

券種ごとに、回収率への寄与 = 券種の割合 × 見込みの的中率 × 当たりの数の比 × 当たった組の見積もり × 払戻の比 と書ける。
- 券種の割合 … 買った額のうち、その券種の割合
- 見込みの的中率 … 買うときの見込みの当たる確率の平均
- 当たりの数の比 … 実際の当たり ÷ 見込みの当たり
- 当たった組の見積もり … 当たった組の、買うときに見込んだ払戻の平均（高い組が当たると大きくなる）
- 払戻の比 … 当たった組の、実際の払戻 ÷ 見込んだ払戻（平均どうし）
差は、対数の平均で重みを付けて5つに割り振る（残りが出ない分け方）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NAMES = ("券種の割合", "見込みの的中率", "当たりの数の比", "当たった組の見積もり", "払戻の比")


def parts(bets: pd.DataFrame) -> pd.DataFrame:
    """券種 → 5つの値と、回収率への寄与。``bets`` は、返還を除いた、同じ金額の組の表（ticket・p・odds・back・hit）。"""
    rows = {}
    for ticket, some in bets.groupby("ticket"):
        hit = some[some["hit"]]
        rows[ticket] = {"券種の割合": len(some) / len(bets), "見込みの的中率": some["p"].mean(), "当たりの数の比": some["hit"].sum() / some["p"].sum(), "当たった組の見積もり": hit["odds"].mean(), "払戻の比": hit["back"].mean() / hit["odds"].mean()}
    table = pd.DataFrame(rows).T
    return table.assign(寄与=table[list(NAMES)].prod(axis=1))


def difference(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    """（券種 × 原因）の、回収率の差への寄与。全部を足すと、``after`` と ``before`` の回収率の差になる。"""
    old, new = parts(before), parts(after)
    gap = np.log(new[list(NAMES)] / old[list(NAMES)])
    whole = np.log(new["寄与"] / old["寄与"])
    weight = np.where(whole.abs() > 1e-12, (new["寄与"] - old["寄与"]) / whole.where(whole.abs() > 1e-12, 1.0), new["寄与"])
    return gap.mul(weight, axis=0)
