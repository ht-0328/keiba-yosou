"""通知に添える「単勝の狙い馬の単勝の過去の成績」の値（南関東）。読むのは notice/top_single.py（置き場の中の名前は top_single.AIMED）。

- 2024 年 7 月から … 通知の計算と同じ値（決めた方式が保存した盤。south_seen.py）で数える。
- その前（2022 年 1 月〜2024 年 6 月）… 決めた方式の盤が無いので、元ファイルから作り直した表（s01〜s03。先生の形は決めた方式と同じ）で数える。
"""

from __future__ import annotations

import pandas as pd

import places
import south_seen
import tally

import base  # noqa: E402

#: 通知に出す期間の名前と、その中身（数える期間の名前）。
EARLY = ("2022年1月〜2024年6月", ("2022", "2023", "2024前"))
SEEN = (("2024年7月〜2026年3月", ("作る", "選ぶ")), ("2026年4月〜12月", ("最後",)))
TOP_HITS = 5


def span(name: str, picks: pd.DataFrame) -> dict[str, float | str]:
    """1つの期間の値（top_single.line が読む形）。"""
    live = picks[~picks["refund"]]
    back = live["back"].sort_values(ascending=False)
    if live.empty:
        return {"name": name, "count": 0, "rate": float("nan"), "hit": float("nan"), "without5": float("nan")}
    return {"name": name, "count": len(live), "rate": float(back.mean()), "hit": float((back > 0).mean()), "without5": float(back.iloc[TOP_HITS:].sum() / len(live))}


def spans() -> list[dict[str, float | str]]:
    early, seen = tally.picked(tally.load(base.SOUTH)), tally.picked(south_seen.board())
    return [span(EARLY[0], early[early["period"].isin(EARLY[1])]), *(span(name, seen[seen["period"].isin(periods)]) for name, periods in SEEN)]
