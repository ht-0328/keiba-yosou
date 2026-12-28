"""買い方の形と、手早い成績（候補の表 cands-K<分>.parquet から）。

形 = どの券種の候補を・期待値いくつ以上で・レースごとに何点まで買い・賭け金をどう割るか。買うレースは「期待の利益」（p×(期待値−1) を候補で足したもの）の大きい順に、購入率の線で選ぶ。
賭け金の割り方: 均等 = 1点ずつ同じ／払戻均等 = 当たる確率に比例（当たりやすい組に厚く。どれが当たっても受け取る額が近くなる）。
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import setup

import bench

P_FLOOR = 0.01


@dataclass(frozen=True)
class Form:
    name: str
    kinds: tuple[str, ...]
    ev: float = 1.0
    points: int = 99
    p_min: float = P_FLOOR
    even: bool = False          # 真なら1点ずつ同じ賭け金
    single_when_no_frame: bool = False          # 枠連の売られないレースだけ、単勝も候補にする


def chosen(table: pd.DataFrame, form: Form) -> pd.DataFrame:
    """線を超えた候補（レースごとに、期待値の高い順に points 点まで）と、賭け金の重み w（レースの中の合計 1）・レースの点 score。"""
    kinds = table["ticket"].isin(form.kinds)
    if form.single_when_no_frame:
        framed = set(table.loc[table["ticket"] == "枠連", "race_id"])
        kinds |= (table["ticket"] == "単勝") & ~table["race_id"].isin(framed)
    pool = table[kinds & (table["p"] >= form.p_min) & (table["ev"] >= form.ev)]
    if form.points < 99:
        order = pool.sort_values(["race_id", "ev"], ascending=[True, False])
        pool = order[order.groupby("race_id").cumcount() < form.points]
    weight = pd.Series(1.0, index=pool.index) if form.even else pool["p"]
    out = pool.assign(w=weight / weight.groupby(pool["race_id"]).transform("sum"))
    out["score"] = (out["w"] * (out["ev"] - 1.0)).groupby(out["race_id"]).transform("sum")
    return out


def by_race(picked: pd.DataFrame) -> pd.DataFrame:
    """1行1レース: 賭けた 1 円あたりの払戻（ret）・点数・当たったか・点。"""
    work = picked.assign(back=picked["w"] * picked["paid"])
    return work.groupby("race_id").agg(race_date=("race_date", "first"), venue=("venue", "first"), ret=("back", "sum"), points=("w", "size"), score=("score", "first")).reset_index()


def limit(races: pd.DataFrame, rate: float) -> float:
    """「作る」で、購入率が ``rate`` になる点の線（候補のあるレースがそれより少なければ、全部買う）。"""
    first, end = setup.PERIODS["作る"]
    total = int(bench.races()["date"].between(first, end, inclusive="left").sum())
    scores = races.loc[(races["race_date"] >= first) & (races["race_date"] < end), "score"]
    return float(scores.nlargest(max(1, int(round(total * rate)))).min())


def stats(races: pd.DataFrame) -> dict[str, dict[str, float]]:
    """期間ごとの成績。どのレースも同じ額を賭けたとした回収率。"""
    renamed = races.rename(columns={"ret": "paid"})
    out = {**bench.spans(renamed, setup.PERIODS), **bench.spans(renamed, setup.HALVES)}
    for name in setup.PERIODS:
        first, end = setup.PERIODS[name]
        part = races[(races["race_date"] >= first) & (races["race_date"] < end)]
        out[name]["点数"] = float(part["points"].mean()) if len(part) else np.nan
        out[name]["下"], out[name]["上"] = bench.width(renamed, name)
    return out


def line(found: dict[str, dict[str, float]]) -> str:
    text = [f"{name} {s['購入率']:4.0%}（{s['点']}R）{s['点数']:.1f}点 的中{s['的中']:4.0%} {s['回収率'] * 100:5.1f}%（{s['下'] * 100:.0f}〜{s['上'] * 100:.0f}・除5 {s['除5'] * 100:.0f}）" if s["点"] else f"{name} なし" for name, s in found.items() if name in setup.PERIODS]
    return " | ".join(text) + " | " + " ".join(f"{found[name]['回収率'] * 100:.0f}" for name in setup.HALVES)


def variants(form: Form, **changes: list) -> list[Form]:
    """1つの設定だけを変えた形の並び。"""
    return [replace(form, name=f"{form.name}・{key}={value}", **{key: value}) for key, values in changes.items() for value in values]
