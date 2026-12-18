"""材料の表（1頭1行。オッズの断面と全頭の予想の確率）から、モデルが使う特徴量を作る。学ぶときも当てるときも同じ計算を通す。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .late_columns import (
    FEATURES,
    FIELD_SIZE,
    HORSE_NO,
    MATERIAL_COLUMNS,
    ODDS_A,
    ODDS_B,
    ODDS_BACK_2,
    ODDS_BACK_5,
    ODDS_BACK_35,
    ODDS_FIRST,
    ODDS_NOW,
    PLACE_HIGH,
    PLACE_LOW,
    PLACE_LOW_A,
    RACE_DATE,
    RACE_ID,
    TOP3_FREE,
    TOP3_MODEL,
    WIN_FREE,
    WIN_MODEL,
)

#: 確率の対数を取るときの下限。
_FLOOR = 1e-4


class LateFeatures:
    """レースの中で比べる特徴量（市場の見立て・人気順・予想と市場の差）は、渡した行のレースごとに計算する。
    今の単勝オッズと当日の予想の確率が無い馬は、取消などで買えないので行ごと外す（外した残りで市場の見立てを作る）。
    先にレースと馬番の順に並べてから計算する（同じオッズ・同じ確率の馬の順位は「先に出た行が上」で決まるので、渡した行の順で値が変わらないように）。
    レースID は地方の 16 桁（9〜10 桁目が競馬場コード、15〜16 桁目がレース番号）。"""

    def build(self, material: pd.DataFrame) -> pd.DataFrame:
        """材料の列に ``FEATURES`` の列を足した表（行は買える馬だけ）。"""
        missing = [column for column in MATERIAL_COLUMNS if column not in material.columns]
        if missing:
            raise ValueError(f"材料の表に列が足りません: {'・'.join(missing)}")
        frame = material[(material[ODDS_NOW] > 0) & material[WIN_MODEL].notna()].copy()
        frame[RACE_ID] = frame[RACE_ID].astype(str)
        frame = frame.sort_values([RACE_ID, HORSE_NO], kind="stable").reset_index(drop=True)
        races = frame.groupby(RACE_ID)
        frame["lw"] = np.log(frame[ODDS_NOW])
        frame["over"] = races[ODDS_NOW].transform(lambda odds: (1 / odds).sum())
        frame["mkt"] = (1 / frame[ODDS_NOW]) / frame["over"]
        frame["rank"] = races[ODDS_NOW].rank(method="first")
        frame["lplo"] = self._log(frame[PLACE_LOW])
        frame["lphi"] = self._log(frame[PLACE_HIGH])
        for name, column in (("mom_a", ODDS_A), ("mom_b", ODDS_B), ("mom_first", ODDS_FIRST),
                             ("mom_2", ODDS_BACK_2), ("mom_5", ODDS_BACK_5), ("mom_35", ODDS_BACK_35)):
            frame[name] = frame["lw"] - self._log(frame[column])
        frame["fav_lw"] = races["lw"].transform("min")
        frame["venue"] = frame[RACE_ID].str[8:10].astype(int)
        frame["race_no"] = frame[RACE_ID].str[14:16].astype(int)
        frame["field_size"] = frame[FIELD_SIZE].astype(float)
        frame["p1_thu"] = frame[WIN_FREE].astype(float)
        frame["p3_thu"] = frame[TOP3_FREE].astype(float)
        frame["p3_st"] = frame[TOP3_MODEL].astype(float)
        frame["p1_stn"] = frame[WIN_MODEL] / races[WIN_MODEL].transform("sum")
        market = np.log(frame["mkt"].clip(lower=_FLOOR))
        frame["st_gap"] = np.log(frame["p1_stn"].clip(lower=_FLOOR)) - market
        frame["thu_gap"] = np.log(frame["p1_thu"].clip(lower=_FLOOR)) - market
        frame["st_rank"] = races[WIN_MODEL].rank(ascending=False, method="first")
        frame["plc_gap"] = frame["lplo"] - frame["lw"]
        frame["dow"] = pd.to_datetime(frame[RACE_DATE]).dt.dayofweek
        frame["mkt2"] = frame.groupby(RACE_ID)["mkt"].transform(lambda share: share.nlargest(2).sum())
        frame["ent"] = frame.groupby(RACE_ID)["mkt"].transform(lambda share: -(share * np.log(share)).sum())
        return self._movement(frame).sort_values([RACE_ID, HORSE_NO]).reset_index(drop=True)

    def _movement(self, frame: pd.DataFrame) -> pd.DataFrame:
        """順位のずれと動きの特徴量（``MOVEMENT_FEATURES``）。前の断面の無い馬の値は欠損のまま。"""
        races = frame.groupby(RACE_ID)
        frame["thu_rank"] = races[WIN_FREE].rank(ascending=False, method="first")
        frame["st3_rank"] = races[TOP3_MODEL].rank(ascending=False, method="first")
        frame["rank_gap"] = frame["rank"] - frame["st_rank"]
        frame["rank_gap_thu"] = frame["rank"] - frame["thu_rank"]
        frame["p3_gap"] = np.log(frame["p3_st"].clip(lower=_FLOOR)) + frame["lplo"]
        frame["fav_mom"] = races["mom_a"].transform("min")
        frame["mom_sd"] = races["mom_a"].transform("std")
        frame["st_max"] = races["p1_stn"].transform("max")
        frame["st_ent"] = races["p1_stn"].transform(lambda share: -(share * np.log(share.clip(lower=1e-6))).sum())
        frame["plo_mom"] = frame["lplo"] - self._log(frame[PLACE_LOW_A])
        frame["rank_chg"] = frame["rank"] - races[ODDS_A].rank(method="first")
        return frame

    @staticmethod
    def matrix(features: pd.DataFrame) -> pd.DataFrame:
        """モデルに渡す特徴量だけの表（``FEATURES`` の並び）。"""
        return features[list(FEATURES)].astype(float)

    @staticmethod
    def _log(odds: pd.Series) -> pd.Series:
        """オッズの対数。無い・0 のオッズは欠損のまま（モデルは欠損を扱える）。"""
        values = pd.to_numeric(odds, errors="coerce").astype(float)
        return np.log(values.where(values > 0))
