"""通知に添える「単勝の狙い馬の単勝の過去の成績」の値（南関東・高知ファイナル・交流重賞）。読むのは notice/top_single.py（置き場の中の名前は top_single.AIMED）。

南関東
- 2024 年 7 月から … 通知の計算と同じ値（決めた方式が保存した盤。south_seen.py）で数える。
- その前（2022 年 1 月〜2024 年 6 月）… 決めた方式の盤が無いので、元ファイルから作り直した表（s01〜s03。先生の形は決めた方式と同じ）で数える。
高知ファイナル・交流重賞
- 元ファイルから作り直した表を、通知で作れる形（s03_teacher.py の「通知の形」。先生の形は、対象の決まり close_value.RULES のもの）にして数える。
  どちらの選び方も、2020 年からの全部の年の結果を見てから選んだもの（選ぶのに使っていない期間が無い）。交流重賞は、年に約 10 頭しかいない。
"""

from __future__ import annotations

import pandas as pd

import places
import south_seen
import tally

import base  # noqa: E402
import close_value  # noqa: E402
import s03_teacher  # noqa: E402

#: 通知に出す期間の名前と、その中身（数える期間の名前）。
EARLY = ("2022年1月〜2024年6月", ("2022", "2023", "2024前"))
SEEN = (("2024年7月〜2026年3月", ("作る", "選ぶ")), ("2026年4月〜12月", ("最後",)))
#: 通知で作れる形の表で数える対象の、通知に出す期間の名前と、その中身。交流重賞は頭数が少ないので、2つに分ける。
REBUILT = {
    base.KOCHI_FINAL: (("2020年〜2021年", ("2020〜21",)), ("2022年〜2023年", ("2022〜23",)), ("2024年〜2026年", ("2024前", "選ぶ", "最後"))),
    base.GRADED: (("2020年〜2023年", ("2020〜21", "2022〜23")), ("2024年〜2026年", ("2024前", "選ぶ", "最後"))),
}
TOP_HITS = 5


def span(name: str, picks: pd.DataFrame) -> dict[str, float | str]:
    """1つの期間の値（top_single.line が読む形）。"""
    live = picks[~picks["refund"]]
    back = live["back"].sort_values(ascending=False)
    if live.empty:
        return {"name": name, "count": 0, "rate": float("nan"), "hit": float("nan"), "without5": float("nan")}
    return {"name": name, "count": len(live), "rate": float(back.mean()), "hit": float((back > 0).mean()), "without5": float(back.iloc[TOP_HITS:].sum() / len(live))}


def table_of(target: str) -> pd.DataFrame:
    """通知で作れる形の馬の表（先生の形は、その対象の決まりのもの）。"""
    return tally.load(target, form=close_value.RULES[target].teacher, teacher=s03_teacher.NOTICE)


def picks_of(target: str) -> pd.DataFrame:
    """高知ファイナル・交流重賞の単勝の狙い馬の行（1レース1頭。通知で作れる形の表から、通知と同じ決まりで選ぶ）。"""
    rule = close_value.RULES[target]
    return tally.picked(table_of(target), rule.line, rule.chance_min, rule.stay)


def spans(target: str = base.SOUTH) -> list[dict[str, float | str]]:
    if target in REBUILT:
        found = picks_of(target)
        return [span(name, found[found["period"].isin(periods)]) for name, periods in REBUILT[target]]
    early, seen = tally.picked(tally.load(base.SOUTH)), tally.picked(south_seen.board())
    return [span(EARLY[0], early[early["period"].isin(EARLY[1])]), *(span(name, seen[seen["period"].isin(periods)]) for name, periods in SEEN)]
