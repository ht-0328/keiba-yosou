"""重ねた点数（H24）を付けた馬の単位の表を、分析用の列（着順・人気・条件・期間の名前）と一緒に作る。元DB は読まない。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..analysis.paths import CACHE
from .common_table import common_table
from .h24_stacked_common import MULTIPLIERS
from .race_day_table import complete_races
from .signal_families import FAMILIES
from .stacked_score import stack_forward

#: 期間の名前 → 最初の日と最後の日（台帳の 3.1）。
PERIODS = {"探す": ("2021-01-01", "2024-12-31"), "確かめる": ("2025-01-01", "2026-09-30"), "1回見た": ("2026-10-01", "2026-12-13")}
#: 系統ごとの倍率の列。
G_COLUMNS = [f"g_{family}" for family in FAMILIES]
_DETAILS = ["出走頭数", "class_order", "芝ダ", "距離"]
_MARKET = ["won", "placed", "final_odds", "q_final", "top3_final", "rank", "popularity", "place_pay"]


def stacked_horses() -> pd.DataFrame:
    """列: H24 の系統ごとの倍率 ＋ p（重ねた確率）・e（点数）・above（上を向いた系統の数）・ratio（p ÷ 市場）・period と、着順・人気・複勝の払戻・レースの条件。

    行は 2020年〜2026年12月13日のレース（レース・馬番の順）。点数が付くのは 2021年から。
    """
    return with_scores(detailed(pd.read_parquet(CACHE / MULTIPLIERS)), G_COLUMNS)


def detailed(multipliers: pd.DataFrame) -> pd.DataFrame:
    """馬ごとの倍率の表に、着順・人気・複勝の払戻・レースの条件の列を足す（学習用の表から）。

    勝ち負け・確定の単勝オッズ・市場の確率も、学習用の表の今の値に置き直す（とっておいた表の 2026年10月から先の行は、発走前のオッズが入っていた）。
    """
    horses, features, _ = common_table()
    details = pd.concat([horses[["race_id", "no", *_MARKET]], features[_DETAILS].reset_index(drop=True)], axis=1)
    return multipliers.drop(columns=_MARKET, errors="ignore").merge(details, on=["race_id", "no"], how="left")


def with_scores(multipliers: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """``columns`` を重ねた確率と点数を付ける。勝ち馬が1頭で列のそろったレースだけを返す。

    重みを決めるのにだけ使う最初の年（2020年）の行は、p が NaN・period が空の文字で残る。
    """
    frame = complete_races(multipliers, ["q_final", *columns])
    score = stack_forward(frame, columns)
    frame["year"] = frame["date"].dt.year
    frame["p"], frame["e"] = score.probability, score.extra
    frame["ratio"] = frame["p"] / frame["q_final"]
    frame["above"] = (frame[G_COLUMNS].to_numpy() > 0).sum(axis=1)
    frame["period"] = period_names(frame["date"])
    return frame


def period_names(dates: pd.Series) -> np.ndarray:
    """日付ごとの期間の名前（どの期間にも入らない日は空の文字）。"""
    names = np.full(len(dates), "", dtype=object)
    for name, (first, last) in PERIODS.items():
        names[((dates >= pd.Timestamp(first)) & (dates <= pd.Timestamp(last))).to_numpy()] = name
    return names


def variant_horses() -> pd.DataFrame:
    """系統のモデルの別の版（``h27_family_variants.py``）の列を全部付けた馬の表。g_ の列は別の版の表のもの（H24 と同じ作り）。"""
    from .h27_family_variants import variants

    base = pd.read_parquet(CACHE / MULTIPLIERS).drop(columns=G_COLUMNS)
    return detailed(base.merge(variants().drop(columns=["date"]), on=["race_id", "no"], how="inner"))
