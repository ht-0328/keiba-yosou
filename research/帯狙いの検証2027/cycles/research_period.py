"""研究に使ってよい日と、値を固定したあとの評価の期間を1か所に置く。研究の表を読むところで、この決まりを破る行があれば止める。"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

#: 研究（探す・確かめる・1回見た）に使ってよい最後の開催日。これより後のレースの値を、研究の表・材料・重みに入れない。
RESEARCH_LAST_DAY = date(2026, 12, 13)
#: 段ごとの点数のモデルと重みを固定した日（``forward_freeze.py`` を動かした日）。
FIX_DAY = date(2027, 1, 2)
#: 封をした期間（値を固定したあとに起きたレースだけ）。最終の確かめ（H40〜H42・H59）は、この期間のレースだけで数える。
SEALED_FIRST_DAY, SEALED_LAST_DAY = date(2027, 1, 3), date(2027, 6, 30)

RESEARCH, BEFORE_FIX, SEALED, LATER = "研究", "固定前の未使用", "封をした期間", "その後"


def period_of(day: date) -> str:
    """開催日がどの期間に入るか。

    「固定前の未使用」= 研究の表には入れていないが、値を固定する前に起きたレース（2026年12月14日〜2027年1月2日）。
    固定したあとのレースではないので、最終の確かめの主な指標には入れない（参考として別に並べる）。
    """
    if day <= RESEARCH_LAST_DAY:
        return RESEARCH
    if day <= FIX_DAY:
        return BEFORE_FIX
    return SEALED if day <= SEALED_LAST_DAY else LATER


def check_research_dates(dates: pd.Series | np.ndarray, what: str) -> None:
    """``dates`` に研究に使ってよい最後の日より後の日があれば ``ValueError``（研究の表を読んだ直後に呼ぶ）。"""
    values = pd.to_datetime(pd.Series(np.asarray(dates))).dropna()
    if len(values) and values.max().date() > RESEARCH_LAST_DAY:
        raise ValueError(f"{what} に、研究に使ってよい最後の日（{RESEARCH_LAST_DAY}）より後の行がある（いちばん新しい日 {values.max().date()}）")


def check_before_fix(dates: pd.Series | np.ndarray, what: str) -> None:
    """``dates`` に、値を固定した日より後の日があれば ``ValueError``。

    前の段階の研究（H05〜H18 の発走前の板）は 2026年12月20日までを使ったので、研究の最後の日ではなく、固定した日で止める。
    固定した日より後のレースは、封をした期間の最終の確かめ以外では読まない。
    """
    values = pd.to_datetime(pd.Series(np.asarray(dates))).dropna()
    if len(values) and values.max().date() > FIX_DAY:
        raise ValueError(f"{what} に、値を固定した日（{FIX_DAY}）より後の行がある（いちばん新しい日 {values.max().date()}）。封をした期間は研究で読まない")


def sealed_rows(dates: pd.Series | np.ndarray) -> np.ndarray:
    """``dates`` のうち、封をした期間（固定したあとのレース）に入る行。"""
    values = pd.to_datetime(pd.Series(np.asarray(dates)))
    return ((values >= pd.Timestamp(SEALED_FIRST_DAY)) & (values <= pd.Timestamp(SEALED_LAST_DAY))).to_numpy()
