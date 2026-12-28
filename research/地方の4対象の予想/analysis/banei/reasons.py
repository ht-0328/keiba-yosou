"""◎の馬を、世間より高く見た理由を、材料の組ごとに分ける部品（1段目の残したモデルを使う）。

1段目には、同じ材料から学んだ「勝つ力」（a1。着順だけから学ぶ）と「世間の見立て」（crowd。確定の単勝の票の割合を当てる）がある。
木の予想は、材料ごとの点の足し算に分けられる（LightGBM の pred_contrib）。レースの平均からの差をとり、勝つ力 − 世間の見立て を材料の組ごとに足すと、
どの材料を世間より重く見たかが分かる。点は対数なので、+0.1 は「勝ち目をおよそ1割高く見た」という意味。
"""

from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

import runs
import kept_models
import n04_ability

OURS, PUBLIC = "a1", "crowd"


def parts(rows: pd.DataFrame, names: list[str], first: str, seed: int, kind: str) -> np.ndarray:
    """馬 × 材料 の点（1頭ぶんを足すと、その馬の点のレースの平均からの差になる）。"""
    model = lgb.Booster(model_str=kept_models.file_of(first, seed, kind).read_text(encoding="utf-8"))
    points = pd.DataFrame(model.predict(rows[names], pred_contrib=True)[:, :-1])
    return (points - points.groupby(rows["race_id"].to_numpy()).transform("mean")).to_numpy()


def differences(races: set[str], seeds: list[int]) -> pd.DataFrame:
    """``races`` の全部の馬の、材料の組ごとの「勝つ力 − 世間の見立て」（種の平均）。"""
    groups, out = json.loads((runs.DATA / "groups.json").read_text(encoding="utf-8")), []
    for source in kept_models.SOURCES:
        table, names = n04_ability.load(source)
        for first, end in n04_ability.folds(source):
            rows = table[(table["date"] >= first) & (table["date"] < end) & table["race_id"].isin(races)].reset_index(drop=True)
            if rows.empty:
                continue
            gap = np.mean([parts(rows, names, first, seed, OURS) - parts(rows, names, first, seed, PUBLIC) for seed in seeds], axis=0)
            each = pd.DataFrame(gap, columns=names)
            out.append(rows[["race_id", "horse_no"]].assign(**{group: each[some].sum(axis=1) for group, some in groups.items()}))
    return pd.concat(out, ignore_index=True)


def of_top(bets: pd.DataFrame, gaps: pd.DataFrame) -> pd.DataFrame:
    """買ったレースの◎の馬だけ（``bets`` は bought.bets の表）。レース → 材料の組。"""
    top = bets.drop_duplicates("race_id")[["race_id", "◎"]].rename(columns={"◎": "horse_no"})
    return top.merge(gaps, on=["race_id", "horse_no"], how="left", validate="one_to_one").set_index("race_id").drop(columns="horse_no")


def table_of(tops: pd.DataFrame, races: pd.DataFrame) -> pd.DataFrame:
    """材料の組ごとの、点の平均（期間ごと・3期間）と、その組がいちばん大きな理由だったレースの数・回収率。点の大きい順。``races`` は bought.per_race の表。"""
    whole = races.join(tops.assign(理由=tops.idxmax(axis=1)), how="inner")
    out = pd.DataFrame({"3期間": tops.mean(), "高く見た割合": (tops > 0).mean()})
    for period, part in whole.groupby("期間"):
        found = part.groupby("理由").agg(レース=("stake", "size"), stake=("stake", "sum"), paid=("paid", "sum"))
        out[period], out[f"レース {period}"], out[f"回収率 {period}"] = part[tops.columns].mean(), found["レース"], found["paid"] / found["stake"]
    return out.sort_values("3期間", ascending=False)
