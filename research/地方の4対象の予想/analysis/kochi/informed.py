"""締め切りのオッズまで知っている予想: 買い方の見込みを、数本の大きな当たりに左右されずに測るための物差し。

確定の単勝オッズを使うので、買う時刻には分からない。**予想と買い目の入力には使わない。**

作り: 決めた方式と同じ材料・同じ学び方（final_fit: 高知の全レースで学んだ係数をファイナルに合わせて直すのと、ファイナルだけで学ぶのの平均）を、確定の単勝オッズの行に当てる。
年ごとに、その年より前のレースだけで学ぶ。券種ごとに、締め切りの市場と混ぜる重みは「作る」の当たり外れだけで決める（1 より大きくはしない = 予想より強気には見ない）。
"""

from __future__ import annotations

import dataclasses
import functools
import json

import cases as case_table
import evaluate_final
import final_fit
import here  # noqa: F401
import mixing
import numpy as np
import pandas as pd
import seen_periods
import stage_model
import tally
from cases import Case
from race_view import RaceView

STARTS = [f"{year}-01-01" for year in range(2020, 2027)]
SCORES, WEIGHTS = seen_periods.WORK / "締め切りの予想.parquet", seen_periods.WORK / "締め切りの予想の重み.json"
CLOSED = 0                   # 当てる側の「発走何分前か」の代わり（0 = 締め切り）
MOST = 1.0                   # 混ぜる重みの上限


def scores() -> pd.DataFrame:
    """もう見た3期間のファイナルの点数（race_id・horse_no・s1・s2・s3）。1回作ったら使い回す。"""
    if SCORES.exists():
        return pd.read_parquet(SCORES)
    seen_periods.read_opened()
    data = final_fit.Data((), "最後", seen_periods.END)
    data.applied[CLOSED] = data.learn[data.learn["is_target"]].reset_index(drop=True)
    made = final_fit.walk(data, evaluate_final.NAMES, starts=STARTS)[0][CLOSED]
    made.to_parquet(SCORES, index=False)
    return made


@functools.lru_cache(maxsize=1)
def by_race() -> dict[str, pd.DataFrame]:
    return {race: part.set_index("horse_no")[["s1", "s2", "s3"]] for race, part in scores().groupby("race_id")}


def order_of(view: RaceView) -> np.ndarray:
    """1レースの着順の確率（1着 i・2着 j・3着 k。馬の並びは ``view`` と同じ）。"""
    part = by_race()[view.race_id].reindex(view.numbers)
    if part.isna().any(axis=None):
        raise ValueError(f"{view.race_id}: 締め切りの予想に無い馬がいます")
    return stage_model.order_from_scores(*[part[stage].to_numpy() for stage in ("s1", "s2", "s3")])


def known(table: list[Case]) -> list[Case]:
    """同じレースの、予想の確率だけを締め切りの予想に入れ替えたもの（見込みを数えるときだけに使う。買い目は元の Case で組む）。"""
    return [dataclasses.replace(case, view=dataclasses.replace(case.view, order=order_of(case.view))) for case in table]


@functools.lru_cache(maxsize=1)
def weights() -> dict[str, float]:
    """券種ごとの、締め切りの市場と混ぜる重み（「作る」だけで決めた値）。1回決めたら使い回す。"""
    if WEIGHTS.exists():
        return json.loads(WEIGHTS.read_text(encoding="utf-8"))
    table = known(tally.load(14))
    found = {ticket: round(min(mixing.best(mixing.logs(table, ticket), "作る")[0], MOST), 2) for ticket in case_table.TICKETS}
    WEIGHTS.write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    return found


def scale(table: list[Case]) -> tally.Scale:
    """見込みの回収率を数える物差し。"""
    return tally.Scale(weights(), known(table))


def blended(case: Case) -> np.ndarray:
    """締め切りの3連単の市場と、いちばん合う重みで混ぜた着順の確率。くじ引きで運の幅を数えるときに使う（全券種を同じ着順で精算できる）。"""
    close = case_table.close_chance(case, "3連単")
    return close + weights()["3連単"] * (order_of(case.view) - close)
