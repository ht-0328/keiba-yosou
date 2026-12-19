"""重賞の1着・3着以内を、単勝市場を基準に重賞の出走だけで学ぶ。"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from yosou.shared.feature.odds import TOP3_RATE, WIN_RATE, MarketPlaces

# 着順・脚質を使う部分は必ず過去走側。対戦相手の力も、その対戦より前の重賞実績から作る。
HISTORY = """
WITH runs AS (
    SELECT race_id, race_date::date AS day, horse_id, horse_no, grade_code AS grade,
           surface, venue, distance_m, finish, field_size, style, last3f_rank, win_odds,
           coalesce(finish BETWEEN 1 AND 3, false)::int AS placed,
           CASE WHEN finish>0 THEN 1.0-(finish-1)/greatest(field_size-1,1) ELSE 0 END AS quality
    FROM facts WHERE ran AND surface IN ('芝','ダート')
), form AS (
    SELECT *, coalesce(sum(placed) FILTER (WHERE grade IN ('A','B','C')) OVER (
        PARTITION BY horse_id ORDER BY day RANGE BETWEEN INTERVAL 365 DAY PRECEDING AND INTERVAL 1 DAY PRECEDING
    ),0) AS graded_places
    FROM runs
), rivals AS (
    SELECT *, (sum(graded_places) OVER (PARTITION BY race_id)-graded_places)/greatest(field_size-1,1) AS opposition
    FROM form
), recent AS (
    SELECT t.race_id,t.horse_id,p.*,row_number() OVER (
        PARTITION BY t.race_id,t.horse_id ORDER BY p.day DESC,p.race_id DESC) AS pos,
        date_diff('day',p.day,t.day) AS gap, t.surface=p.surface AND t.venue=p.venue AS course_match,
        t.surface=p.surface AND abs(t.distance_m-p.distance_m)<=200 AS distance_match
    FROM targets t JOIN rivals p ON p.horse_id=t.horse_id AND p.day<t.day
)
SELECT race_id, horse_id, count(*) AS starts, avg(quality) AS recent_form,
    avg(quality) FILTER(WHERE grade IN ('A','B','C')) AS graded_form,
    sum(placed) FILTER(WHERE grade IN ('A','B','C')) AS graded_places,
    avg(quality) FILTER(WHERE course_match) AS course_form,
    avg(quality) FILTER(WHERE distance_match) AS distance_form,
    avg(opposition) AS rivals, avg(opposition*quality) AS against_strong,
    avg((style IN ('逃げ','先行'))::int) AS forward,
    avg((last3f_rank BETWEEN 1 AND 3)::int) AS closing,
    max(quality) FILTER(WHERE pos=1) AS prep_form,
    max((grade IN ('A','B','C'))::int) FILTER(WHERE pos=1) AS prep_graded,
    max(quality) FILTER(WHERE pos=1)-avg(quality) FILTER(WHERE pos>1) AS progress,
    least(min(gap),365) AS rest
FROM recent WHERE pos<=5 GROUP BY 1,2
"""

FEATURES = (
    "starts",
    "recent_form",
    "graded_form",
    "graded_places",
    "course_form",
    "distance_form",
    "rivals",
    "against_strong",
    "forward",
    "closing",
    "prep_form",
    "prep_graded",
    "progress",
    "rest",
    "front_pressure",
    "closing_chance",
    "g1_experience",
    "support",
    "market_gap",
)


def features(con, targets: pd.DataFrame) -> pd.DataFrame:
    """targets は予想する開催の出走馬。確定着順や払戻は学習の正解・精算にだけ使う。"""
    con.register("targets", targets)
    try:
        past = con.execute(HISTORY).df()
    finally:
        con.unregister("targets")
    x = targets.merge(past, how="left", on=["race_id", "horse_id"], validate="one_to_one")
    market = MarketPlaces().of(x)
    x["base_win"], x["base_place"] = market[WIN_RATE], market[TOP3_RATE]
    pressure = x.forward.groupby(x.race_id).transform("mean") - 0.25
    x["front_pressure"] = pressure * x.forward
    x["closing_chance"] = pressure * x.closing
    x["g1_experience"] = x.graded_places * x.grade.eq("A")
    x["support"] = np.log(x.base_win.clip(lower=1e-6))
    x["market_gap"] = x.recent_form - x.base_place
    return x


def _offset(x: pd.DataFrame, target: str) -> np.ndarray:
    return logit(x["base_" + target].to_numpy(float).clip(1e-6, 1 - 1e-6))


def train(x: pd.DataFrame, target: str) -> dict:
    """ロジスティック回帰。市場の対数オッズを固定項にし、少数の重賞から学ぶ補正をL2で抑える。"""
    y = x.finish.between(1, 1 if target == "win" else 3).fillna(False).to_numpy(float)
    values = x[list(FEATURES)].astype(float)
    mean, scale = values.mean().fillna(0), values.std().fillna(0).clip(lower=1e-6)
    z = ((values - mean) / scale).fillna(0).clip(-4, 4).to_numpy()
    offset = _offset(x, target)

    def loss(beta):
        score = offset + z @ beta
        return np.logaddexp(0, score).sum() - y @ score + 100 * (beta @ beta), z.T @ (expit(score) - y) + 200 * beta

    fit = minimize(loss, np.zeros(len(FEATURES)), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(fit.message)
    return {"mean": mean.tolist(), "scale": scale.tolist(), "weights": fit.x.tolist()}


def predict(x: pd.DataFrame, models: dict) -> pd.DataFrame:
    out = x.copy()
    for target, total in (("win", 1), ("place", 3)):
        model = models[target]
        values = x[list(FEATURES)].to_numpy(dtype=float, na_value=np.nan)
        z = np.nan_to_num((values - model["mean"]) / model["scale"]).clip(-4, 4)
        scores = _offset(x, target) + z @ model["weights"]
        # レース内の確率の合計が1頭、3頭になるよう切片だけをそろえる。
        groups = pd.factorize(x.race_id)[0]
        lo, hi = np.full(groups.max() + 1, -40.0), np.full(groups.max() + 1, 40.0)
        for _ in range(40):
            mid = (lo + hi) / 2
            low = np.bincount(groups, weights=expit(scores + mid[groups])) < total
            lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
        out[target] = expit(scores + mid[groups])
    return out
