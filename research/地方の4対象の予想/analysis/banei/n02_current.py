"""今の方式（tools/ばんえいの予想）を、その四半期より前だけで学び直しながら数える。

    n02_current.py fit <種>     … 予想を作る（data/current-<種>.parquet）
    n02_current.py score        … 成績を数える（02-今の方式.md）

材料・モデル・買い目・印は、道具のコードをそのまま読み込んで使う。違いは学ぶ期間だけ。賭け金は1点100円。
"""

from __future__ import annotations

import sys

import pandas as pd

import runs
import base
import common
import money
import odds
import report

from ばんえいの予想 import banei_model
from ばんえいの予想.banei_feature_builder import BaneiFeatureBuilder
from ばんえいの予想.trifecta_picker import TrifectaPicker


def fit(seed: int) -> None:
    banei_model._PARAMS.update(num_threads=runs.THREADS, seed=seed)
    table = runs.confirmed()
    builder = BaneiFeatureBuilder()
    features = builder.build(table)
    parts = []
    for first, end in runs.quarters("2024-01-01", base.FINAL_FROM):
        model = banei_model.BaneiModel.fit(features[features["date"] < first], builder.names())
        test = features[(features["date"] >= first) & (features["date"] < end)]
        parts += [model.predict(race)[["rid", "umaban", "p_win", "c_win"]] for _, race in test.groupby("rid", sort=False)]
        print(first, len(test), flush=True)
    pd.concat(parts, ignore_index=True).to_parquet(runs.DATA / f"current-{seed}.parquet", index=False)


def bets_of(table: pd.DataFrame) -> pd.DataFrame:
    picker, rows = TrifectaPicker(), []
    for race_id, race in table.groupby("rid", sort=False):
        rows += [(race_id, "3連単", *pick.order, 100) for pick in picker.pick(race["umaban"].tolist(), race["p_win"].tolist(), race["c_win"].tolist())]
    return pd.DataFrame(rows, columns=["race_id", "ticket", "a", "b", "c", "stake"])


OLD = runs.base.PROJECT.parent / "keiba-yosou" / "reports" / "ばんえいの予想" / "data"
#: 前の探索が残した、年ごとに学び直した予想（同じ材料・同じ作り方で、種だけが違う）。
OLD_SEEDS = {"年ごと・種0": "one0", "年ごと・種1": "one1", "年ごと・種2": "one2", "年ごと・種5": "one5", "年ごと・種8": "one8", "年ごと・種10個の平均": "ens10"}


def score() -> None:
    book, lines = money.Book.read(), ["# 今の方式の成績（オッズを見ない3連単。当てる時期より前だけで学び直した形）", ""]
    now = runs.DATA / "current-2026.parquet"
    tables = {"今の種・四半期ごと": pd.read_parquet(now)} if now.exists() else {}
    tables |= {name: pd.read_parquet(OLD / f"pred-{file}.parquet", columns=["rid", "umaban", "p_win", "c_win"], filters=[("rid", ">=", "2024"), ("rid", "<", "20260401")]) for name, file in OLD_SEEDS.items()}
    for period in ("作る", "選ぶ"):
        races = odds.races(base.BANEI, period)
        results = []
        for name, table in tables.items():
            bets = bets_of(table[table["rid"].isin(races["race_id"])])
            results.append(report.evaluate(name, races, bets, book))
            print(period, report.line(results[-1]), flush=True)
        lines += [f"## {period}", "", report.markdown([results[0], results[-1]], detail=False), "", *[f"- {report.line(result)}" for result in results], ""]
    (runs.FOLDER / "02-今の方式.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    common.lower_priority()
    fit(int(sys.argv[2])) if sys.argv[1] == "fit" else score()
