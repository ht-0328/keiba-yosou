"""南関東の大井だけの、単勝の狙い馬の決まり（notice/close_value.py の VENUE_RULES）の成績を、報告（単勝の探索/大井の狙い馬.md）に書く。

    PYTHONUTF8=1 .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/single/s07_oi.py" < /dev/null

南関東の決まり（締め切りの見立ての期待値で選ぶ。s06_aimed_bets.py）は、4場のうち大井だけ、単勝の回収率が低かった。大井のレースだけで選び直したのが、大井の決まり。
読むのは s01〜s03 が作った表と、決めた方式が保存した盤だけ（学習しない・元DB を読まない・研究の表を書き換えない）。
- 大井の決まりは、大井の前の半分の期間（2022 年〜2024 年 6 月）の成績だけで形を選び、後ろの半分（2024 年 7 月〜）で確かめた（``chosen_early``）。
- 選んだあとに、買う時刻を替えた表・通知と同じ値の盤でも数えた。ほかの競馬場では、同じ形は南関東の決まりより悪い（大井だけに使う理由）。
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

import places
import s06_aimed_bets as common
import south_seen
import tally

import base  # noqa: E402
import close_value  # noqa: E402
from aim_rule import AimRule  # noqa: E402

OUT = places.FOLDER / "大井の狙い馬.md"
CODE, NAME = close_value.OI_CODE, close_value.OI
RULE = close_value.VENUE_RULES[(base.SOUTH, CODE)]
SOUTH_RULE = close_value.RULES[base.SOUTH]
EARLY, LATE = common.EARLY, common.LATE
HALVES = (("前の半分（2022年〜2024年6月）", EARLY), ("後ろの半分（2024年7月〜）", LATE))
#: 形を選ぶ確かめで試す値（選ぶ値が今のオッズの期待値か・線・確率の下限・オッズの動きの下限・固い型を除くか）。
GRID = ((True, False), (1.1, 1.2, 1.3, 1.4), (0.01, 0.03, 0.05), (None, -0.1, 0.0), (False, True))
#: 形を選ぶときに要る頭数の下限（前の半分の全部と、その中の1つの期間）。
ENOUGH, ENOUGH_SPAN = 100, 30
#: 前の半分の上から、この数の形の中から選ぶ。
SHORTLIST = 10
HEAD = common.HEAD


def shape_name(rule: AimRule) -> str:
    value = "今のオッズの期待値" if rule.now else "締め切りの見立ての期待値"
    stay = "" if rule.stay is None else f"・オッズの動きの予想 {rule.stay:g} 以上"
    return f"{value} {rule.line:g} 以上・確率 {rule.chance_min:.0%} 以上{stay}{'・固い型を除く' if rule.open_only else ''}"


def halves(picks: pd.DataFrame, races: pd.Series) -> list[dict]:
    """前の半分・後ろの半分・通しの成績（1行ずつ）。``races`` は期間ごとのレースの数。"""
    counts = {name: int(races.reindex(list(periods)).fillna(0).sum()) for name, periods in HALVES}          # 盤には、前の半分の期間が無い
    rows = [common.row_of(name, picks[picks["period"].isin(periods)], counts[name]) for name, periods in HALVES if counts[name]]
    return [*rows, common.row_of(common.ALL, picks, int(races.sum()))]


def compared(table: pd.DataFrame) -> list[str]:
    """大井の決まりと南関東の決まりを、同じ大井のレースで比べる（期間ごと・前後の半分）。"""
    races = table.groupby("period")["race_id"].nunique()
    own, shared = tally.by_rule(table, RULE), tally.by_rule(table, SOUTH_RULE)
    return ["### 大井の決まり（期間ごと）", "", *common.lines_of(common.by_period(table, own), HEAD),
            "### 大井の決まり（前の半分・後ろの半分）", "", *common.lines_of(halves(own, races), HEAD),
            "### 南関東の決まりを大井に当てたとき（前の半分・後ろの半分）", "", *common.lines_of(halves(shared, races), HEAD)]


def overlap(table: pd.DataFrame) -> list[str]:
    """2つの決まりの馬を、両方が選ぶ馬・大井の決まりだけの馬・南関東の決まりだけの馬に分けた成績。"""
    own, shared = tally.by_rule(table, RULE), tally.by_rule(table, SOUTH_RULE)
    keys = lambda picks: pd.Series(list(zip(picks["race_id"], picks["horse_no"])), index=picks.index)          # noqa: E731
    in_shared, in_own = keys(own).isin(set(keys(shared))), keys(shared).isin(set(keys(own)))
    rows = []
    for title, picks in (("両方が選ぶ馬", own[in_shared]), ("大井の決まりだけが選ぶ馬", own[~in_shared]), ("南関東の決まりだけが選ぶ馬", shared[~in_own])):
        rows += [common.row_of(f"{title}・{name.split('（')[0]}", picks[picks["period"].isin(periods)], 1, "馬") for name, periods in HALVES]
    return ["### 2つの決まりが選ぶ馬の違い", "", *common.lines_of(rows, ["馬", *[name for name in HEAD[1:] if name != "購入率"]])]


def buy_times() -> list[str]:
    """買う時刻（発走の何分前の発表か）を替えたとき。"""
    rows = []
    for minutes in common.BUY_MINUTES:
        table = oi(tally.load(base.SOUTH, minutes))
        picks = tally.by_rule(table, RULE)
        for name, periods in (*HALVES, (common.ALL, (*EARLY, *LATE))):
            rows.append(common.row_of(f"{minutes} 分前・{name.split('（')[0]}", picks[picks["period"].isin(periods)], table.loc[table["period"].isin(periods), "race_id"].nunique(), "買う時刻"))
    return ["### 買う時刻を替えたとき", "", *common.lines_of(rows, ["買う時刻", *HEAD[1:]])]


def scored(table: pd.DataFrame) -> pd.DataFrame:
    """試す形の全部の、前の半分と後ろの半分の成績（1行1形。前の半分に頭数の足りる形だけ）。"""
    rows = []
    for now, line, chance, stay, open_only in itertools.product(*GRID):
        rule = AimRule(line, chance, "", stay=stay, open_only=open_only, now=now)
        live = tally.by_rule(table, rule)[lambda found: ~found["refund"]]
        early, late = live[live["period"].isin(EARLY)], live[live["period"].isin(LATE)]
        sizes = early.groupby("period").size().reindex(EARLY).fillna(0)
        if len(early) < ENOUGH or sizes.min() < ENOUGH_SPAN:
            continue
        both = lambda part: float((part["back"].mean() + part["place_back"].mean()) / 2)          # noqa: E731
        rows.append({"rule": rule, "形": shape_name(rule), "前 頭": len(early), "前 単勝": early["back"].mean(), "前 複勝": early["place_back"].mean(), "前 単勝＋複勝": both(early),
                     "前 いちばん悪い期間": min(both(part) for _, part in early.groupby("period")),
                     "後 頭": len(late), "後 単勝": late["back"].mean(), "後 複勝": late["place_back"].mean(), "後 単勝＋複勝": both(late)})
    return pd.DataFrame(rows).sort_values("前 単勝＋複勝", ascending=False).reset_index(drop=True)


def chosen_early(table: pd.DataFrame) -> list[str]:
    """前の半分の期間だけで形を選んで、後ろの半分で数える。"""
    found = scored(table)
    head = ["前の順", "形", "前 頭", "前 単勝", "前 複勝", "前 単勝＋複勝", "前 いちばん悪い期間", "後 頭", "後 単勝", "後 複勝", "後 単勝＋複勝"]
    short = found.head(SHORTLIST)
    picked = short.loc[short["前 いちばん悪い期間"].idxmax()]
    rows = [{"前の順": order + 1, **row} for order, row in found.head(2 * SHORTLIST).drop(columns="rule").iterrows()]
    for title, rule in (("南関東の決まり", SOUTH_RULE), ("大井の決まり", RULE)):
        same = found[[item == AimRule(rule.line, rule.chance_min, "", stay=rule.stay, open_only=rule.open_only, now=rule.now) for item in found["rule"]]]
        rows += [{"前の順": f"{title}（{order + 1} 番め）", **row} for order, row in same.drop(columns="rule").iterrows()]
    tops = [{"前の順": f"上から {count} の形の平均", "形": "", **{name: float(found.head(count)[name].mean()) for name in head[2:]}} for count in (5, SHORTLIST, 2 * SHORTLIST)]
    middle = {"前の順": "全部の形のまん中", "形": f"{len(found)} 通り", **{name: float(found[name].median()) for name in head[2:]}}
    link = found["前 単勝＋複勝"].corr(found["後 単勝＋複勝"], method="spearman")
    return ["## 形を選ぶ確かめ（大井の前の半分の期間だけで選んで、後ろの半分で数える）", "",
            f"選ぶ値（今のオッズの期待値か、締め切りの見立ての期待値か）・線 {GRID[1]}・確率の下限 {GRID[2]}・オッズの動きの予想の下限 {GRID[3]}（None は見ない）・固い型を除くかの組み合わせを、"
            f"大井の {'・'.join(EARLY)} の成績（単勝＋複勝の回収率）だけで並べた。前の半分に {ENOUGH} 頭・どの期間にも {ENOUGH_SPAN} 頭いる形だけ（{len(found)} 通り）。",
            f"決まりは、上から {SHORTLIST} の形のうち、前の半分の3つの期間でいちばん悪い期間の値がいちばん高い形にした（{picked['形']}）。",
            f"前の半分の順位と後ろの半分の順位のつながり（順位の相関）は {link:.2f}。", "",
            *lines_table([*rows, *tops, middle], head)]


def lines_table(rows: list[dict], head: list[str]) -> list[str]:
    """回収率の列を % で書く表。"""
    def cell(name: str, value: object) -> str:
        if value is None or value != value:
            return "－"
        if isinstance(value, (float, np.floating)):
            return f"{value:,.0f}" if name.endswith("頭") else f"{value:.1%}"
        return f"{value:,}" if isinstance(value, (int, np.integer)) else str(value)
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(cell(name, row.get(name)) for name in head) + " |" for row in rows), ""]


def elsewhere(south: pd.DataFrame, other: pd.DataFrame) -> list[str]:
    """同じ形を、ほかの競馬場に当てたとき（大井だけに使う理由）。当たりの数と見込みの当たりも並べる。"""
    rest = tally.of_venue(south, "", base.SOUTH)
    rows = []
    for place, table in ((NAME, oi(south)), ("川崎・浦和・船橋", rest), ("対象外（4対象でない全競馬場。2024 年〜）", other)):
        for title, rule in (("大井の決まり", RULE), ("南関東の決まり", SOUTH_RULE)):
            picks = tally.by_rule(table, rule)[lambda found: found["period"] != ""]
            rows.append(common.row_of(f"{place}・{title}", picks, table.loc[table["period"] != "", "race_id"].nunique(), "競馬場と決まり"))
    return ["## 同じ形を、ほかの競馬場に当てたとき", "",
            "大井の決まりの形は、大井では南関東の決まりより良いが、川崎・浦和・船橋では南関東の決まりのほうが良い。大井では、決まりの馬が、予想の勝つ確率（見込みの当たり）より多く勝っている。", "",
            *common.lines_of(rows, ["競馬場と決まり", *HEAD[1:]])]


def oi(table: pd.DataFrame) -> pd.DataFrame:
    """大井のレースの馬だけ（数える期間の中）。"""
    return tally.of_venue(table[table["period"] != ""], CODE, base.SOUTH)


def whole(south: pd.DataFrame, board: pd.DataFrame) -> list[str]:
    """南関東の4場の合計（通知と同じ決まり。大井は大井の決まり、ほかは南関東の決まり）と、4場とも南関東の決まりのときの比べ。"""
    out = ["## 南関東の4場の合計（通知と同じ決まり）", "", "大井は大井の決まり、川崎・浦和・船橋は南関東の決まり。", ""]
    cash = []
    for title, table in (("元ファイルから作り直した表（2022 年〜）", south), ("通知の計算と同じ値（盤。2024 年 7 月〜）", board)):
        live = table[table["period"] != ""]
        picks, before = tally.by_rules(live, base.SOUTH), tally.by_rule(live, SOUTH_RULE)
        races = live["race_id"].nunique()
        out += [f"### {title}", "", *common.lines_of([*common.by_period(live, picks), common.row_of("4場とも南関東の決まりのとき（通し）", before, races)], HEAD)]
        cash += [common.money(f"{title}・通知と同じ決まり", picks), common.money(f"{title}・大井だけ", tally.by_rule(oi(table), RULE))]
    return [*out, f"### 単勝と複勝を {common.STAKE} 円ずつ買ったときの、お金の動き", "", *common.lines_of(cash, list(cash[0]))]


def rules() -> list[str]:
    return [f"# {NAME}の単勝の狙い馬（大井だけの決まり）の成績", "",
            "南関東の決まり（締め切りの見立ての期待値 = 予想の勝つ確率 × 買う時刻の単勝オッズ × exp(オッズの動きの予想) で選ぶ。狙い馬の買い目.md）は、4場のうち大井だけ、単勝の回収率が低かった（下の「南関東の決まりを大井に当てたとき」の表）。",
            "大井のレースだけで、形を選び直した。", "",
            f"大井の決まり（notice/close_value.py の VENUE_RULES）: 今のオッズの期待値（予想の勝つ確率 × 買う時刻の単勝オッズ。オッズの動きの予想を掛けない）が {RULE.line:g} 以上・"
            f"予想の勝つ確率が {RULE.chance_min:.0%} 以上・オッズの動きの予想が {RULE.stay:g} 以上（オッズが大きくは下がらない見込み）の馬のうち、いちばん高い馬（1レース1頭）。固い型のレースでも選ぶ。",
            f"その馬の{'・'.join(RULE.tickets)}を {common.STAKE} 円ずつ買う。", "",
            f"南関東の決まりとの違い: 選ぶ値にオッズの動きの予想を掛けない（締め切りまでにオッズが上がる見込みを、当てにしない）・線が {SOUTH_RULE.line:g} でなく {RULE.line:g}・"
            f"確率の下限が {SOUTH_RULE.chance_min:.0%} でなく {RULE.chance_min:.0%}・オッズの動きの予想の下限が {SOUTH_RULE.stay:g} でなく {RULE.stay:g}・固い型のレースを除かない。", "",
            "- 回収率は、同じ額ずつ買ったとき。返還の馬は数えない。除5・除10 は、単勝の払戻の大きい 5 件・10 件を除いた回収率。幅は、開催日を入れ替えて 2,000 回数え直した 95% の幅。",
            "- 見込みの当たりは、選んだ馬の予想の勝つ確率の合計。",
            "- 形は、大井の前の半分の期間の成績だけで選んだ（節「形を選ぶ確かめ」）。後ろの半分・買う時刻を替えた表・盤は、選ぶのに使っていない。"
            "ただし、大井だけを選び直すことにしたのは、5年分の競馬場ごとの成績を見てから。", ""]


def main() -> None:
    south, board, other = tally.load(base.SOUTH), south_seen.board(), tally.load(base.OTHER)
    lines = [*rules(),
             "## 大井: 元ファイルから作り直した表（2022 年〜。買う時刻は発走 14 分前の発表）", "", *compared(oi(south)), *overlap(oi(south)), *buy_times(),
             "## 大井: 通知の計算と同じ値（決めた方式が保存した盤。2024 年 7 月〜）", "", *compared(oi(board)),
             *chosen_early(oi(south)), *elsewhere(south, other), *whole(south, board)]
    OUT.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"書いた: {OUT}")


if __name__ == "__main__":
    main()
