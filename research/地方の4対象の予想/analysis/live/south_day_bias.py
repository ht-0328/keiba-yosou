"""当日の傾向の材料（同じ日・同じ競馬場の、レース番号が前のレースの勝ち馬の位置取りと枠）を、これから走るレースの行に入れる。

前の研究の a01_features.day_bias は、勝ち馬のいるレースにだけ値を付ける（勝ち馬の表から、前のレースの平均を作る）。まだ走っていないレースには勝ち馬がいないので、
そのままだと値が全部欠ける。走ったあとに作った表（学習と並行記録に使う表）では値が入っているので、同じ式で、前のレースの分だけを数えて入れる。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SCRATCHED = "1"
NAMES = ("f_today_winner_corner4", "f_today_winner_post", "f_today_races_before", "f_today_front_fit", "f_today_post_fit")


def _number(column: pd.Series) -> pd.Series:
    """数の列にする。値の無い所（pd.NA・None・空）は欠損（NaN）にする。"""
    return pd.to_numeric(column, errors="coerce").astype(float)


def before(today: pd.DataFrame, venue: str, race_no: int) -> tuple[float, float, float]:
    """（前のレースの勝ち馬の、4コーナーの位置 ÷ 頭数の平均, 馬番 ÷ 頭数の平均, 前のレースの数）。``today`` はその日の事実表の行。前のレースが無ければ、平均は欠損。
    当日の速報には、勝ち馬の4コーナーの位置がまだ入っていないレースがある。そのレースは位置取りの平均から外す（どのレースにも無ければ、位置取りの平均は欠損）。"""
    rows = today[(today["venue_code"] == venue) & (today["race_no"] < race_no) & (today["abnormal"] != SCRATCHED)]
    field = rows.groupby("race_id")["horse_no"].transform("size").astype(float)
    won = (rows["finish"] == 1).fillna(False).to_numpy(bool) & rows["ran"].fillna(False).to_numpy(bool)
    winners = pd.DataFrame({"race_no": rows["race_no"], "w_corner": _number(rows["corner4"]) / field, "w_post": _number(rows["horse_no"]) / field})[won]
    races = winners.groupby("race_no")[["w_corner", "w_post"]].mean()
    count = len(races)
    if not count:
        return float("nan"), float("nan"), 0.0
    return float(races["w_corner"].mean()), float(races["w_post"].mean()), float(count)


def filled(rows: pd.DataFrame, today: pd.DataFrame, race_no: int) -> pd.DataFrame:
    """``rows``（判断するレースの特徴量の行）の、当日の傾向の5つの列を入れ直す。式は a01_features.day_bias と同じ。"""
    corner, post, count = before(today, str(rows["venue_code"].iloc[0]), race_no)
    early = np.nan_to_num(rows["f_early_share_mean3"].to_numpy(float), nan=0.5)
    values = {"f_today_winner_corner4": corner, "f_today_winner_post": post, "f_today_races_before": count,
              "f_today_front_fit": (0.5 - corner) * (0.5 - early), "f_today_post_fit": (0.5 - post) * (0.5 - rows["f_post_share"].to_numpy(float))}
    return rows.assign(**{name: np.asarray(value, dtype="float32") if np.ndim(value) else np.float32(value) for name, value in values.items()})
