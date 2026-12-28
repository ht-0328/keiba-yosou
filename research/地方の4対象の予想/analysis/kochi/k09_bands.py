"""3連単の全部の組を、期待値（確率 × 見積もりのオッズ）の帯に分けて、実際の回収率と比べる（たくさんの組で見るので、形の比べより偶然に強い）。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/kochi/k09_bands.py" <何分前> <予想> [<予想> …]

「配る」は、払戻がそろうように 1÷見積もりオッズ の金額で買ったときの回収率（大穴の1発に左右されにくい）。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import here  # noqa: E402
import common  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import setup_race  # noqa: E402

EDGES = [0, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 99]


def all_combos(lab: setup_race.Lab, model: str) -> pd.DataFrame:
    """全レースの3連単の全部の組（確率・見積もりのオッズ・期待値・1着2着3着の人気・払戻）。除外の馬を含む組は入れない。"""
    parts = []
    for view in lab.views(model):
        count = len(view.numbers)
        i, j, k = (axis.ravel() for axis in np.indices((count,) * 3))
        keep = (i != j) & (i != k) & (j != k) & ~np.isin(view.numbers, list(lab.fast.gone.get(view.race_id, ())))[np.stack([i, j, k])].any(axis=0)
        i, j, k = i[keep], j[keep], k[keep]
        paid = np.zeros(len(i))
        for (race, ticket, a, b, c), value in lab.hits.get(view.race_id, {}).items():
            paid[(view.numbers[i] == a) & (view.numbers[j] == b) & (view.numbers[k] == c)] = value / 100.0
        parts.append(pd.DataFrame({"race_id": view.race_id, "p": view.chance("3連単")[i, j, k], "price": view.price("3連単")[i, j, k], "r1": view.rank[i], "r2": view.rank[j], "r3": view.rank[k], "paid": paid}))
    d = pd.concat(parts, ignore_index=True)
    d["ev"] = d["p"] * d["price"]
    return d.merge(lab.races.reset_index().assign(period=setup_race.part_of(lab.races))[["race_id", "period"]], on="race_id")


def summary(d: pd.DataFrame, key) -> pd.DataFrame:
    d = d.assign(key=key, w=1.0 / d["price"])
    d["back"] = d["w"] * d["paid"]
    d["expect"] = d["w"] * d["ev"]
    g = d.groupby(["key", "period"], observed=True).agg(組=("paid", "size"), 的中=("paid", lambda v: int((v > 0).sum())), 見込み=("ev", "mean"), 平ら=("paid", "mean"), w=("w", "sum"), b=("back", "sum"), e=("expect", "sum"))
    g["配る"], g["配る見込み"] = g["b"] / g["w"], g["e"] / g["w"]
    return g.drop(columns=["w", "b", "e"]).unstack("period")


def main() -> None:
    common.lower_priority()
    lab = setup_race.Lab(int(sys.argv[1]))
    lab.hits = {}
    for key, value in lab.fast.paid.items():
        if key[1] == "3連単":
            lab.hits.setdefault(key[0], {})[key] = value
    for model in sys.argv[2:]:
        d = all_combos(lab, model)
        band = pd.cut(d["ev"], EDGES)
        print(f"== {model}: 全部の組\n", summary(d, band).round(3).to_string())
        head = d["r1"] == 1
        print("-- 1番人気が1着の組\n", summary(d[head], band[head]).round(3).to_string())
        print("-- 1番人気が1着でない組\n", summary(d[~head], band[~head]).round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
