"""当日の傾向の材料（同じ日・同じ競馬場の、2つ前までのレースの勝ち馬の位置取りと枠）を、これから走るレースの行に入れる。

前の研究の a01_features.day_bias は、勝ち馬のいるレースにだけ値を付ける（勝ち馬の表から、前のレースの平均を作る）。まだ走っていないレースには勝ち馬がいないので、
そのままだと値が全部欠ける。走ったあとに作った表（学習と並行記録に使う表）では値が入っているので、同じ式で、2つ前までのレースの分だけを数えて入れる。
直前のレースは、決める時刻までに届いていても使わない（届くかどうかで、学習と過去の確かめの表とずれるため。何レース前までかは a01_features.KNOWN_BEFORE）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import live_places  # noqa: F401
import base  # noqa: F401  前の研究の部品（a01_features）の置き場を、検索の順番に足す
import a01_features

SCRATCHED = "1"
NAMES = ("f_today_winner_corner4", "f_today_winner_post", "f_today_races_before", "f_today_front_fit", "f_today_post_fit")


def _number(column: pd.Series) -> pd.Series:
    """数の列にする。値の無い所（pd.NA・None・空）は欠損（NaN）にする。"""
    return pd.to_numeric(column, errors="coerce").astype(float)


def _until(today: pd.DataFrame, venue: str, last: int) -> tuple[pd.DataFrame, np.ndarray]:
    """同じ競馬場の、``last`` R までの行（出走取消を除く）と、そのうち勝ち馬の着順が届いている行。"""
    rows = today[(today["venue_code"] == venue) & (today["race_no"] <= last) & (today["abnormal"] != SCRATCHED)]
    return rows, (rows["finish"] == 1).fillna(False).to_numpy(bool) & rows["ran"].fillna(False).to_numpy(bool)


def before(today: pd.DataFrame, venue: str, race_no: int) -> tuple[float, float, float]:
    """（2つ前までのレースの勝ち馬の、4コーナーの位置 ÷ 頭数の平均, 馬番 ÷ 頭数の平均, そのレースの数）。``today`` はその日の事実表の行。そのレースが無ければ、平均は欠損。
    当日の速報には、勝ち馬の4コーナーの位置がまだ入っていないレースがある。そのレースは位置取りの平均から外す（どのレースにも無ければ、位置取りの平均は欠損）。"""
    rows, won = _until(today, venue, race_no - a01_features.KNOWN_BEFORE)
    field = rows.groupby("race_id")["horse_no"].transform("size").astype(float)
    winners = pd.DataFrame({"race_no": rows["race_no"], "w_corner": _number(rows["corner4"]) / field, "w_post": _number(rows["horse_no"]) / field})[won]
    races = winners.groupby("race_no")[["w_corner", "w_post"]].mean()
    count = len(races)
    if not count:
        return float("nan"), float("nan"), 0.0
    return float(races["w_corner"].mean()), float(races["w_post"].mean()), float(count)


def arrived(today: pd.DataFrame, venue: str, race_no: int) -> dict[str, object]:
    """決める時刻に、同じ日・同じ競馬場の前のレースの結果がどこまで届いていたか（通知の記録に残すだけで、材料には使わない）。

    材料に使う2つ前までのレースが届いているか・直前のレースがどれくらい届くかを、あとで記録から数えられるようにする。
    例: {"着順": [1, 2], "4コーナーの位置": [1], "直前のレース": "着順だけ"}（数はレース番号。3R を決めるとき、2R は着順だけ届いていた）。
    """
    rows, won = _until(today, venue, race_no - 1)
    finish = sorted({int(number) for number in rows["race_no"][won]})
    corner = sorted({int(number) for number in rows["race_no"][won & _number(rows["corner4"]).notna().to_numpy()]})
    last = race_no - 1
    state = "無い（最初のレース）" if last < 1 else "全部" if last in corner else "着順だけ" if last in finish else "届いていない"
    return {"着順": finish, "4コーナーの位置": corner, "直前のレース": state}


def filled(rows: pd.DataFrame, today: pd.DataFrame, race_no: int) -> pd.DataFrame:
    """``rows``（判断するレースの特徴量の行）の、当日の傾向の5つの列を入れ直す。式は a01_features.day_bias と同じ。"""
    corner, post, count = before(today, str(rows["venue_code"].iloc[0]), race_no)
    early = np.nan_to_num(rows["f_early_share_mean3"].to_numpy(float), nan=0.5)
    values = {"f_today_winner_corner4": corner, "f_today_winner_post": post, "f_today_races_before": count,
              "f_today_front_fit": (0.5 - corner) * (0.5 - early), "f_today_post_fit": (0.5 - post) * (0.5 - rows["f_post_share"].to_numpy(float))}
    return rows.assign(**{name: np.asarray(value, dtype="float32") if np.ndim(value) else np.float32(value) for name, value in values.items()})
