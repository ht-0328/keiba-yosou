"""通知に添える「単勝の狙い馬の単勝の過去の成績」の値（南関東・高知ファイナル・交流重賞）。読むのは notice/top_single.py（置き場の中の名前は top_single.AIMED）。
狙い馬の複勝も買う南関東には、その複勝の成績の値もある（``place_spans``。置き場の中の名前は top_single.AIMED_PLACE）。

南関東（選び方は通知と同じ決まり。川崎・浦和・船橋は close_value.RULES（固い型のレースでは選ばない）、大井は close_value.VENUE_RULES。成績は、決まりごとに分けて数える）
- 2024 年 7 月から … 通知の計算と同じ値（決めた方式が保存した盤。south_seen.py）で数える。固い型かは、通知と同じ勝つ確率で決める。
- その前（2022 年 1 月〜2024 年 6 月）… 決めた方式の盤が無いので、元ファイルから作り直した表（s01〜s03。先生の形は決めた方式と同じ）で数える。固い型かは、予想の勝つ確率で決める。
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


def span(name: str, picks: pd.DataFrame, column: str = "back") -> dict[str, float | str]:
    """1つの期間の値（top_single.line が読む形）。``column`` は、1 買ったときの戻りの列（単勝は back、複勝は place_back）。"""
    live = picks[~picks["refund"]]
    back = live[column].sort_values(ascending=False)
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


def south_picks(code: str = "") -> tuple[pd.DataFrame, pd.DataFrame]:
    """南関東の単勝の狙い馬の行（作り直した表の分と、盤の分）。通知と同じ決まりで選ぶ。

    ``code`` は競馬場の番号（close_value.rules_of の名前）。空なら、競馬場だけの決まりの無い競馬場（川崎・浦和・船橋）の分。
    """
    rule = close_value.rules_of(base.SOUTH)[code]
    early, seen = (tally.of_venue(table, code, base.SOUTH) for table in (tally.load(base.SOUTH), south_seen.board()))
    return tally.by_rule(early, rule), tally.by_rule(seen, rule)


def south_spans(column: str, code: str = "") -> list[dict[str, float | str]]:
    early, seen = south_picks(code)
    return [span(EARLY[0], early[early["period"].isin(EARLY[1])], column), *(span(name, seen[seen["period"].isin(periods)], column) for name, periods in SEEN)]


def spans(target: str = base.SOUTH, code: str = "") -> list[dict[str, float | str]]:
    """狙い馬の単勝の成績。``code`` は、南関東の競馬場の番号（空なら、競馬場だけの決まりの無い競馬場の分）。"""
    if target in REBUILT:
        found = picks_of(target)
        return [span(name, found[found["period"].isin(periods)]) for name, periods in REBUILT[target]]
    return south_spans("back", code)


def place_spans(target: str, code: str = "") -> list[dict[str, float | str]] | None:
    """狙い馬の複勝の成績。複勝を買わない決まりには無い（None）。"""
    if "複勝" not in close_value.rules_of(target)[code].tickets:
        return None
    return south_spans("place_back", code)
