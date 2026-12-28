"""「堅いレースと荒れるレースが混じっている」と見る形の確かめ: 予想の強さの倍率が、レースごとに違うとしたら、着順の当たり具合が良くなるか。

倍率 m（0 = 全馬同じ、1 = 今の予想、2 = 差を2倍）の混ざり方を「作る」だけで学び、その後の期間で当たり具合を比べる。
混ざっているなら、強い馬どうしがそろう見込みは、1つの倍率で出した見込みより高くなる。軸2頭がそろいすぎている理由の候補として確かめた。
"""

from __future__ import annotations

import here  # noqa: F401
import informed
import mixing
import numpy as np
import pandas as pd
import stage_model
from cases import Case

TIMES = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0])
NOW = int(np.flatnonzero(TIMES == 1.0)[0])
STEPS = 2000


def stages(case: Case) -> list[np.ndarray]:
    part = informed.by_race()[case.view.race_id].reindex(case.view.numbers)
    return [part[name].to_numpy() for name in ("s1", "s2", "s3")]


def chances(case: Case) -> np.ndarray:
    """倍率ごとの、実際の着順（1〜3着）になる確率。"""
    out = np.ones(len(TIMES))
    for place, score in enumerate(stages(case)):
        power = np.exp(TIMES[:, None] * (score - score.max()))
        gone = list(case.finish[:place])
        out *= power[:, case.finish[place]] / (power.sum(axis=1) - power[:, gone].sum(axis=1))
    return out


def learn(table: np.ndarray) -> np.ndarray:
    """倍率の混ざり方（合計1）。"""
    share = np.full(len(TIMES), 1.0 / len(TIMES))
    for _ in range(STEPS):
        part = table * share
        share = (part / part.sum(axis=1, keepdims=True)).mean(axis=0)
    return share


def order_of(case: Case, share: np.ndarray) -> np.ndarray:
    """混ざり方で平均した着順の確率。"""
    return sum(weight * stage_model.order_from_scores(*[times * score for score in stages(case)]) for times, weight in zip(TIMES, share) if weight > 1e-3)


def compared(cases: list[Case]) -> tuple[np.ndarray, list[str]]:
    """「作る」で学んだ混ざり方と、今の予想（倍率1だけ）との当たり具合の差（作る・選ぶ・最後・全部）。"""
    cases = [case for case in cases if case.finish is not None]
    table = np.array([chances(case) for case in cases])
    period = np.array([case.period for case in cases])
    share = learn(table[period == "作る"])
    rows = pd.DataFrame({"期間": period, "差": np.log(table @ share) - np.log(table[:, NOW])})
    return share, [mixing.told(mixing.within(rows, scope)["差"]) for scope in mixing.SCOPES]
