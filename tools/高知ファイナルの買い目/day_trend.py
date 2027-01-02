"""その日の、2つ前までのレースだけから作る材料（3着以内に来た馬の位置・枠・人気、騎手のその日の成績）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .same_day import totals_before

_SUMS: tuple[str, ...] = ("s_c4", "s_c1", "s_frame", "s_pop", "n", "w_c4", "w_fav", "finished")
_OUTPUT: tuple[str, ...] = ("day_races", "day_c4", "day_c1", "day_frame", "day_pop", "day_win_c4", "day_fav_win")
_JOCKEY: tuple[str, ...] = ("jday_win", "jday_top3", "jday_n")


class DayTrend:
    """使うのは、買い目を決める時刻に結果が届いている、2つ前までのレース（same_day.py）。直前のレースは、届いていても使わない。
    ``day_races`` はそのうち結果の出ているレースの数。``bias_fit`` は 自分のいつもの4コーナーの位置と、その日に来ている位置の近さ。
    ``frame_fit`` は枠の近さ。"""

    def build(self, d: pd.DataFrame) -> pd.DataFrame:
        d = d.merge(self._races(d), on=["race_date", "race_no"], how="left")
        d = d.merge(self._jockeys(d), on=["race_date", "jockey_code", "race_no"], how="left")
        d["bias_fit"] = -(d["c4rel_m3"] - d["day_c4"]).abs()
        d["frame_fit"] = -(d["frame_no"] - d["day_frame"]).abs()
        return d

    @staticmethod
    def _races(d: pd.DataFrame) -> pd.DataFrame:
        """レースごとの、2つ前までのレースの集計。これから走るレース（3着以内の馬がまだいない）にも行を作る。"""
        placed = d[d["finish"] <= 3].groupby(["race_date", "race_no"]).agg(
            s_c4=("c4rel", "sum"), s_c1=("c1rel", "sum"), s_frame=("frame_no", "sum"), s_pop=("popularity", "sum"), n=("c4rel", "size")).reset_index()
        winners = d[d["finish"] == 1].groupby(["race_date", "race_no"]).agg(
            w_c4=("c4rel", "sum"), w_fav=("popularity", lambda s: float((s == 1).sum()))).reset_index()
        r = d[["race_date", "race_no"]].drop_duplicates()
        r = r.merge(placed, on=["race_date", "race_no"], how="left").merge(winners, on=["race_date", "race_no"], how="left").fillna(0)
        r["finished"] = (r["n"] > 0).astype(float)
        past = totals_before(r, ["race_date"], list(_SUMS))
        heads, races = past["n"].replace(0, np.nan), past["finished"].replace(0, np.nan)
        r["day_races"] = past["finished"]
        r["day_c4"] = past["s_c4"] / heads
        r["day_c1"] = past["s_c1"] / heads
        r["day_frame"] = past["s_frame"] / heads
        r["day_pop"] = past["s_pop"] / heads
        r["day_win_c4"] = past["w_c4"] / races
        r["day_fav_win"] = past["w_fav"] / races
        return r[["race_date", "race_no", *_OUTPUT]]

    @staticmethod
    def _jockeys(d: pd.DataFrame) -> pd.DataFrame:
        rides = d.groupby(["race_date", "jockey_code", "race_no"]).agg(jday_win=("win", "sum"), jday_top3=("top3", "sum"), jday_n=("win", "size")).reset_index()
        rides[list(_JOCKEY)] = totals_before(rides, ["race_date", "jockey_code"], list(_JOCKEY))
        return rides
