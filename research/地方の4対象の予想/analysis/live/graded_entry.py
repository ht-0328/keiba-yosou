"""交流重賞の1レースの出馬表を、過去走の表（graded/c02_ratings.py の列）と同じ形の行にする。結果の列は空のまま。

出馬表の行は研究の部品（graded/today_card.entry_rows）が作る。そこに、発走前に発表された速報（graded_news.News）を重ねる:
出走しなくなった馬を除き、馬体重と増減・騎手変更（負担重量も）・馬場状態を入れる。速報が無い値は、空（馬場状態は「まだ分からない」の 0）のまま。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import graded_places  # noqa: F401
import base
import today_card
from graded_news import News

KNOWN_GOING = ("1", "2", "3", "4")
UNKNOWN_GOING = "0"


def going_of(race_id: str, news: News) -> str:
    """馬場状態コード。発表された速報 → レースの表の値（発走のあとに入る）→ まだ分からない（0）の順。"""
    if news.going in KNOWN_GOING:
        return str(news.going)
    race = pd.read_parquet(base.DATA / "races.parquet", filters=[("race_id", "==", race_id)], columns=["going_dirt"])
    recorded = str(race["going_dirt"].iloc[0]).strip() if len(race) else ""
    return recorded if recorded in KNOWN_GOING else UNKNOWN_GOING


def with_news(table: pd.DataFrame, news: News, going: str) -> pd.DataFrame:
    """出馬表の行に速報を重ねる（純粋な関数）。"""
    out = table[~table["horse_no"].isin(news.scratched)].reset_index(drop=True)
    weights = news.weights.drop_duplicates("horse_no", keep="last").set_index("horse_no")
    out["body_weight"] = pd.to_numeric(out["horse_no"].map(weights["body_weight"]), errors="coerce").astype(float)
    out["weight_change"] = pd.to_numeric(out["horse_no"].map(weights["weight_change"]), errors="coerce").astype(float)
    for change in news.jockeys.itertuples():          # 発表の順に重ねる（同じ馬の変更が2回あれば、あとの発表が残る）
        row = out["horse_no"] == change.horse_no
        if str(change.jockey_code or "").strip():
            out.loc[row, "jockey_code"] = str(change.jockey_code).strip()
        if np.isfinite(change.carried) and change.carried > 0:
            out.loc[row, "carried"] = float(change.carried)
    out["condition_code"] = going
    return out


def rows(race_id: str, news: News) -> pd.DataFrame:
    """そのレースの、買う時刻に分かっている出走馬の行。"""
    return with_news(today_card.entry_rows(race_id), news, going_of(race_id, news))
