"""1レースの3連単の全部の組に、市場・予想・合わせた確率を付ける（発走前の板と、保存してある予想から）。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from yosou.shared.combo_value.horse_strength import TOP3_RATIO, WIN_RATIO, HorseStrength
from yosou.shared.combo_value.trifecta_sources import HARVILLE, MARKET as MARKET_COLUMN, TrifectaSources

from 帯狙い.virtual_rules import BLEND, BLEND_WEIGHTS, MARKET, MODEL, STAGE, STAGE_WEIGHTS

#: 対数を取る前の下限と、組番の1頭ぶんの桁数。
_FLOOR = 1e-12
_DIGITS = 2
#: 予想の馬ごとの値のうち、組の確率に要る列。
_NEEDED = ("horse_no", "probability", "win_probability", "market_top3", "market_win")
#: 段ごとの点数の列（1着・2着・3着に置いた馬に当てる順）。
_STAGES = ("s1", "s2", "s3")


class VirtualCombos:
    """``build`` は1行 = 1組の表（列 ``combo``（馬番を2桁ずつ）・``odds``・確率の出どころごとの列）を返す。

    - 市場: 板のオッズの逆数を、レースで合計 1 にそろえた値。
    - 予想: 予想の1着の確率から Harville の式で出した値（レースで合計 1）。
    - 合わせた確率: 市場^a × 予想^b ×（1着の馬の1着の比 × 2・3着の馬の3着以内の比）^c を、レースで合計 1 にそろえた値（重みは ``BLEND_WEIGHTS``）。
    - 段の点数: 市場^w × exp(a × 1着の馬の s1 + b × 2着の馬の s2 + c × 3着の馬の s3) を、レースで合計 1 にそろえた値（重みは ``STAGE_WEIGHTS``）。
      ``scores``（そのレースの馬ごとの点数。列 ``no``・``s1``・``s2``・``s3``）を渡したときだけ付く。点数の無い馬が板にいるレース、
      その年の重みが無いレースには付かない。
    予想に1着の確率か市場の見立ての無い馬がいるレース、板が空のレースは ``LookupError``。比の作り方は本番の組の期待値（``yosou.shared.combo_value``）と同じ。
    """

    def build(self, forecast: dict[str, Any], board: pd.DataFrame, scores: pd.DataFrame | None = None) -> pd.DataFrame:
        horses = pd.DataFrame(forecast.get("horses", []))
        if board.empty or any(name not in horses.columns for name in _NEEDED) or horses[list(_NEEDED)].isna().any().any():
            raise LookupError("板が空か、予想に1着の確率か市場の見立ての無い馬がいる")
        strength = HorseStrength().of(horses.assign(race_id=str(forecast["rid"])))
        rows = self._split(board, str(forecast["rid"]))
        sources = TrifectaSources().of(rows, strength)
        table = strength.set_index("horse_no")
        ratio = (table[WIN_RATIO].reindex(sources["h1"]).to_numpy() * table[TOP3_RATIO].reindex(sources["h2"]).to_numpy()
                 * table[TOP3_RATIO].reindex(sources["h3"]).to_numpy())
        weights = np.asarray(BLEND_WEIGHTS)
        score = (weights[0] * np.log(np.maximum(sources[MARKET_COLUMN].to_numpy(), _FLOOR))
                 + weights[1] * np.log(np.maximum(sources[HARVILLE].to_numpy(), _FLOOR)) + weights[2] * np.log(ratio))
        blend = np.exp(score - score.max())
        odds = rows.set_index(["h1", "h2", "h3"])["odds"].reindex(pd.MultiIndex.from_frame(sources[["h1", "h2", "h3"]])).to_numpy()
        combos = pd.DataFrame({
            "combo": [f"{first:02d}{second:02d}{third:02d}" for first, second, third in sources[["h1", "h2", "h3"]].itertuples(index=False)],
            "odds": odds, MARKET: sources[MARKET_COLUMN].to_numpy(), MODEL: sources[HARVILLE].to_numpy(), BLEND: blend / blend.sum(),
        })
        stage = self._stage(sources, scores, STAGE_WEIGHTS.get(int(str(forecast["rid"])[:4])))
        return combos if stage is None else combos.assign(**{STAGE: stage})

    @staticmethod
    def _stage(sources: pd.DataFrame, scores: pd.DataFrame | None, weights: tuple[float, ...] | None) -> np.ndarray | None:
        """段の点数の確率（組ごと）。点数か重みが無ければ None。"""
        if scores is None or weights is None:
            return None
        by_no = scores.set_index("no")
        parts = [by_no[name].reindex(sources[place]).to_numpy(dtype=float) for name, place in zip(_STAGES, ("h1", "h2", "h3"))]
        if any(np.isnan(part).any() for part in parts):
            return None
        score = weights[0] * np.log(np.maximum(sources[MARKET_COLUMN].to_numpy(), _FLOOR)) + sum(weight * part for weight, part in zip(weights[1:], parts))
        stage = np.exp(score - score.max())
        return stage / stage.sum()

    @staticmethod
    def _split(board: pd.DataFrame, race_id: str) -> pd.DataFrame:
        """板（列 ``combo``・``odds``）の組番を、馬番の列に分ける。"""
        combo = board["combo"].astype(str)
        parts = {f"h{at + 1}": combo.str[_DIGITS * at:_DIGITS * (at + 1)].astype(int) for at in range(3)}
        return pd.DataFrame({"race_id": race_id, **parts, "odds": board["odds"].astype(float)})
