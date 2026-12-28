"""材料を足し算するだけの、レースの中の順位の予想（条件つきロジット）。学ぶ行が少ないファイナルでも崩れにくい、いちばん素直な形。

- 点数 = β0 × 市場の確率の対数 ＋ Σ β × 材料（レースの中の平均との差をとり、ばらつきを 1 にそろえたもの。分からない値は 0）。
- 1着・2着・3着の段を別々に学ぶ（2着・3着は一緒）。β は 0 に近づける（ridge）。市場の係数だけは縮めない。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import here
import a21_softmax
import base
import numpy as np
import pandas as pd
from scipy.optimize import minimize

import stage_model

#: 材料（結果を見る前に決めた。組ごとに外して効きを見る）。
GROUPS = {
    "能力": ["a_lgb_win", "a_lgb_top3", "a_lgb_rank"],
    "速さ": ["sp_m3", "sp_max5", "sp_last", "l3_m3"],
    "着順より評価": ["g_fair_gap_m3", "g_fair_gap_best5", "g_loss_gap_m3", "g_close_loss_m5", "g_fast_loss_m5", "g_beat_pop_m3", "g_against_behind_m3", "g_against_front_m3"],
    "着順の見た目": ["g_placed_m5", "g_placed_last", "prev_finish", "pop_m3"],
    "展開": ["g_led_m5", "g_c1_m3", "g_c4_m3", "g_faded_m3", "s_lone_gap", "x_front_crowd"],
    "当日": ["bias_fit", "frame_fit", "x_day_front", "jday_win", "jday_top3"],
    "ファイナルの成績": ["f_runs", "f_rate", "prev_is_final", "x_prev_final_placed"],
    "人": ["j_top3", "j_lift", "t_top3", "t_form", "jchg", "hj_lift"],
    "変化": ["dist_diff", "class_diff", "carried_diff", "weight_change", "interval_days", "body_weight", "age", "runs_before"],
    "中央": ["g_jra_runs", "g_jra_places", "x_from_jra"],
    "相手": ["n_rivals_next", "n_beaten_next", "n_gap_mean3"],
    "枠": ["frame_no", "x_outside_long"],
}
#: 本命の予想に使う組。「相手」（前走の相手のその後・馬連の売れ方）は、外しても当たり具合が変わらず、当日に作るのに全競馬場の馬連の確定オッズが要るので使わない。
USED = [name for name in GROUPS if name != "相手"]
#: 学習と採点に要る、材料でない列。
KEYS = ["race_id", "race_date", "horse_no", "finish", "lm", "is_target", "distance_m", "field_size", "class_order"]
#: 市場の形の材料（1番人気と大穴の売れ方のくせ。x_plain_share は、「一発逆転」でないふつうの番組のファイナルでだけ効く、市場の確率の対数）。
MARKET = ["x_favorite", "x_longshot", "x_plain_share"]
RIDGE = (30.0, 100.0, 300.0, 1000.0)


def prepared(table: pd.DataFrame) -> pd.DataFrame:
    """掛け合わせの材料を足し、レースの中の平均との差にする（`z_` の列）。"""
    d = table.copy()
    d["x_front_crowd"] = d["g_c1_m3"] * d["s_front3"]
    d["x_day_front"] = d["g_c4_m3"] * d["day_c4"]
    d["x_prev_final_placed"] = ((d["prev_is_final"] == 1) & (d["prev_finish"] <= 3)).astype(float)
    d["x_from_jra"] = (d["g_jra_days"] <= 200).astype(float)
    d["x_outside_long"] = d["frame_no"] * (d["distance_m"] - 1300) / 300
    d["x_favorite"] = (d["pop_now"] == 1).astype(float)
    d["x_longshot"] = (d["pop_now"] >= 10).astype(float)
    d["x_plain_share"] = d["lm"] * d["race_id"].isin(plain_finals()).to_numpy()
    d["interval_days"] = np.log1p(d["interval_days"].clip(0, 365))
    d["runs_before"] = np.log1p(d["runs_before"])
    d["g_jra_runs"], d["g_jra_places"] = np.log1p(d["g_jra_runs"]), np.log1p(d["g_jra_places"])
    names = [name for group in GROUPS.values() for name in group] + MARKET
    values = d[names].astype(float)
    centered = (values - values.groupby(d["race_id"]).transform("mean")).fillna(0.0)
    centered.columns = [f"z_{name}" for name in names]
    return pd.concat([d[[*KEYS, *(["source"] if "source" in d else [])]], centered.astype("float32")], axis=1)


@cache
def plain_finals() -> frozenset[str]:
    """ファイナルレースのうち、副題に「一発逆転」の無い、ふつうの番組のもの（出馬表の時点で分かる）。"""
    races = pd.read_parquet(base.DATA / "races.parquet", columns=["race_id", "target", "subtitle"])
    return frozenset(races.loc[(races["target"] == here.TARGET) & ~races["subtitle"].fillna("").str.contains("一発逆転"), "race_id"])


def columns(groups: list[str]) -> list[str]:
    return [f"z_{name}" for group in groups for name in GROUPS[group]] + [f"z_{name}" for name in MARKET]


@dataclass
class LinearModel:
    names: list[str]
    scale: np.ndarray
    betas: dict[int, np.ndarray]          # 段（1 = 1着、2 = 2着・3着）→ 係数（最初が市場）

    @classmethod
    def fit(cls, table: pd.DataFrame, names: list[str], ridge: float, final_weight: float = 1.0, start: "LinearModel | None" = None) -> "LinearModel":
        """``start`` を渡すと、係数を 0 でなく ``start`` の係数に近づける（高知の全レースで学んだ係数を、ファイナルのレースで少しだけ直す）。"""
        scale = start.scale if start else np.clip(table[names].std().to_numpy(), 1e-6, None)
        stages = [stage_model.stage_rows(table, stage) for stage in (1, 2, 3)]
        rows = {1: stages[0], 2: pd.concat(stages[1:])}
        return cls(names, scale, {stage: _solve(part, names, scale, ridge, final_weight, start.betas[stage] if start else None) for stage, part in rows.items()})

    def scores(self, table: pd.DataFrame) -> pd.DataFrame:
        x = np.column_stack([table["lm"].to_numpy(), np.clip(table[self.names].to_numpy() / self.scale, -4, 4)])
        out = {"race_id": table["race_id"].to_numpy(), "horse_no": table["horse_no"].to_numpy(), "s1": x @ self.betas[1], "s2": x @ self.betas[2]}
        return pd.DataFrame({**out, "s3": out["s2"]})


def _solve(rows: pd.DataFrame, names: list[str], scale: np.ndarray, ridge: float, final_weight: float, center: np.ndarray | None = None) -> np.ndarray:
    x = np.column_stack([rows["lm"].to_numpy(), np.clip(rows[names].to_numpy() / scale, -4, 4)])
    label = rows["label"].to_numpy()
    starts = a21_softmax.race_starts(rows["race_id"].astype(str) + "-" + rows["stage"].astype(str))
    weight = np.where(rows["is_target"], final_weight, 1.0)
    penalty = np.append(0.0, np.full(len(names), ridge))
    center = np.append(1.0, np.zeros(len(names))) if center is None else center

    def loss(beta: np.ndarray) -> tuple[float, np.ndarray]:
        p = a21_softmax.group_softmax(x @ beta, starts)
        value = -(weight * label * np.log(np.clip(p, 1e-12, None))).sum() + 0.5 * (penalty * (beta - center) ** 2).sum()
        return float(value), x.T @ (weight * (p - label)) + penalty * (beta - center)

    return minimize(loss, center.copy(), jac=True, method="L-BFGS-B", options={"maxiter": 200}).x


def needed() -> list[str]:
    """材料の表（k01）から読む列。"""
    made = {name for group in GROUPS.values() for name in group if name.startswith("x_")}
    names = [name for group in GROUPS.values() for name in group if name not in made]
    extra = ["race_id", "race_date", "horse_no", "finish", "ran", "win_odds", "is_target", "distance_m", "field_size", "class_order", "s_front3", "day_c4", "g_jra_days", "pop_m3", "g_c4_m3"]
    return list(dict.fromkeys([*extra, *names]))
