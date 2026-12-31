"""南関東の単勝の狙い馬の決まり（notice/close_value.py の RULES）と、その馬の単勝・複勝を買う「狙い馬の買い目」の成績を、報告（単勝の探索/狙い馬の買い目.md）に書く。
この決まりを4場の全部に当てたときの数字。通知が大井のレースに使う、大井だけの決まり（VENUE_RULES）の確かめは s07_oi.py。

    PYTHONUTF8=1 .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/single/s06_aimed_bets.py" < /dev/null

読むのは s01〜s03 が作った表と、決めた方式が保存した盤だけ（学習しない・元DB を読まない・研究の表を書き換えない）。
数えるデータは3つ。どれも買う時刻は発走 14 分前の発表。
- 南関東の作り直した表（2022 年〜。6つの期間）。固い型かは、予想の勝つ確率で決める。
- 南関東の盤（通知の計算と同じ値。2024 年 7 月〜。3つの期間）。固い型かは、通知と同じ勝つ確率で決める。
- 対象外（4対象でない全競馬場のレース。2024 年〜。3つの期間）。同じ決まりが別のレースでも成り立つかの確かめ。

決まりの条件（確率の下限・オッズが下がらない見込み・固い型を除く）は、この3つの全部を見てから選んだ（選ぶのに使っていない期間が無い）。
それで、条件を1つずつ外した形と、「前の半分の期間だけで形を選んで、残りで数える」確かめも並べる。
"""

from __future__ import annotations

import dataclasses
import itertools

import numpy as np
import pandas as pd

import places
import s05_report
import south_seen
import tally

import base  # noqa: E402
import close_value  # noqa: E402
import race_kind  # noqa: E402
from aim_rule import AimRule  # noqa: E402

from 共通.codes import LOCAL_VENUE_NAMES  # noqa: E402

OUT = places.FOLDER / "狙い馬の買い目.md"
RULE = close_value.RULES[base.SOUTH]
ALL = s05_report.ALL
BUY_MINUTES = (12, 14, 17, 20)
#: 形を選ぶ確かめで試す値（線・確率の下限・オッズの動きの下限・固い型を除くか）。
GRID = ((1.2, 1.3, 1.4), (0.01, 0.03, 0.05), (None, 0.0), (False, True))
#: 形を選ぶのに使う期間（南関東の作り直した表の、前の半分）と、確かめに使う期間。
EARLY, LATE = ("2022", "2023", "2024前"), ("作る", "選ぶ", "最後")
#: 形を選ぶときに要る、期間ごとの頭数の下限（少なすぎる形を選ばない）。
ENOUGH = 100
STAKE = close_value.STAKE
PERCENT = ("購入率", "単勝", "除5", "除10", "単勝の幅の下", "単勝の幅の上", "勝率", "複勝", "複勝の的中", "複勝の幅の下", "複勝の幅の上", "単勝＋複勝")
HEAD = ["期間", "頭", "購入率", "単勝", "除5", "除10", "単勝の幅の下", "単勝の幅の上", "当たり", "見込みの当たり", "勝率", "最大連敗", "複勝", "複勝の的中", "複勝の幅の下", "複勝の幅の上", "単勝＋複勝", "平均人気", "買う時刻のオッズ"]
SHORT = ["形", "頭", "単勝", "除5", "複勝", "複勝の的中", "単勝＋複勝"]


def cell(name: str, value: object) -> str:
    if value is None or value != value:
        return "－"
    if name in PERCENT:
        return f"{value:.1%}"
    return f"{value:,.1f}" if isinstance(value, float) else f"{value:,}" if isinstance(value, (int, np.integer)) else str(value)


def lines_of(rows: list[dict], head: list[str]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(cell(name, row.get(name)) for name in head) + " |" for row in rows), ""]


def place_interval(live: pd.DataFrame) -> tuple[float, float]:
    """複勝の回収率の 95% の幅（単勝と同じく、開催日を入れ替えて数え直す）。"""
    days = live.groupby("date")["place_back"].agg(["sum", "size"]).to_numpy()
    index = np.random.default_rng(tally.SEED).integers(0, len(days), size=(tally.ROUNDS, len(days)))
    totals = days[index]
    values = totals[:, :, 0].sum(axis=1) / totals[:, :, 1].sum(axis=1)
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def row_of(name: str, picks: pd.DataFrame, races: int, title: str = "期間") -> dict:
    """1行の成績（単勝と複勝）。返還の馬は数えない。"""
    live = picks[~picks["refund"]]
    if live.empty:
        return {title: name, "頭": 0}
    found = tally.stats(picks, races)
    wide = len(live) >= 30
    low, high = tally.interval(picks) if wide else (None, None)
    place_low, place_high = place_interval(live) if wide else (None, None)
    place = live["place_back"]
    return {title: name, "頭": found["頭"], "購入率": found["購入率"], "単勝": found["回収率"], "除5": found["除5"], "除10": found["除10"], "単勝の幅の下": low, "単勝の幅の上": high,
            "当たり": found["当たり"], "見込みの当たり": found["見込みの当たり"], "勝率": found["勝率"], "最大連敗": found["最大連敗"],
            "複勝": float(place.mean()), "複勝の的中": float((place > 0).mean()), "複勝の幅の下": place_low, "複勝の幅の上": place_high,
            "単勝＋複勝": float((live["back"].mean() + place.mean()) / 2), "平均人気": found["平均人気"], "買う時刻のオッズ": found["買う時刻のオッズ"]}


def by_period(table: pd.DataFrame, picks: pd.DataFrame) -> list[dict]:
    counts = s05_report.race_counts(table)
    rows = [row_of(name, picks[picks["period"] == name], int(counts[name])) for name in counts.index]
    return [*rows, row_of(ALL, picks[picks["period"] != ""], int(counts.sum()))]


def by_group(table: pd.DataFrame, picks: pd.DataFrame, groups: pd.Series, title: str) -> list[dict]:
    """レースの分け方（race_id → 名前）ごとの成績。"""
    counts = groups.value_counts()
    names = picks["race_id"].map(groups)
    return [row_of(str(name), picks[names == name], int(counts[name]), title) for name in sorted(counts.index)]


def periods_wide(table: pd.DataFrame, shapes: list[tuple[str, pd.DataFrame]]) -> list[str]:
    """形ごとに1行。期間ごとの単勝と複勝の回収率を横に並べ、最後に全部の期間の値。"""
    periods = list(s05_report.race_counts(table).index)
    rows = []
    for title, picks in shapes:
        live = picks[~picks["refund"] & (picks["period"] != "")]
        row = {"形": title}
        for name in periods:
            part = live[live["period"] == name]
            row |= {f"{name} 単勝": part["back"].mean() if len(part) else None, f"{name} 複勝": part["place_back"].mean() if len(part) else None}
        whole = row_of(ALL, picks[picks["period"] != ""], table.loc[table["period"] != "", "race_id"].nunique())
        rows.append(row | {f"{ALL} {key}": whole.get(key) for key in SHORT[1:]})
    head = ["形", *(f"{name} {key}" for name in periods for key in ("単勝", "複勝")), *(f"{ALL} {key}" for key in SHORT[1:])]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return [*out, *("| " + " | ".join(cell(name.rsplit(" ", 1)[-1], row.get(name)) for name in head) + " |" for row in rows), ""]


def shape_name(rule: AimRule) -> str:
    stay = "・オッズが下がらない見込み" if rule.stay is not None else ""
    return f"期待値 {rule.line:g} 以上・確率 {rule.chance_min:.0%} 以上{stay}{'・固い型を除く' if rule.open_only else ''}"


def near_shapes() -> list[tuple[str, AimRule]]:
    """決まりと、その条件を1つずつ外した形・足していく形。"""
    bare = dataclasses.replace(RULE, chance_min=tally.BASE_CHANCE, stay=None, open_only=False)
    steps = [bare, dataclasses.replace(bare, chance_min=RULE.chance_min), dataclasses.replace(bare, chance_min=RULE.chance_min, open_only=True), RULE]
    less = [dataclasses.replace(RULE, chance_min=tally.BASE_CHANCE), dataclasses.replace(RULE, stay=None), dataclasses.replace(RULE, open_only=False)]
    names = ["期待値の線だけ", "＋確率の下限", "＋確率の下限・固い型を除く", "決まり（全部の条件）", "決まりから、確率の下限を外す", "決まりから、オッズの動きの条件を外す", "決まりから、固い型を除く条件を外す"]
    return [(f"{name}（{shape_name(rule)}）", rule) for name, rule in zip(names, [*steps, *less])]


def moved_shapes() -> list[tuple[str, AimRule]]:
    """線と確率の下限を動かした形。"""
    lines = [dataclasses.replace(RULE, line=line) for line in GRID[0]]
    chances = [dataclasses.replace(RULE, chance_min=chance) for chance in (0.02, 0.03, 0.05, 0.08)]
    return [(shape_name(rule), rule) for rule in [*lines, *chances]]


def firm_side(table: pd.DataFrame) -> pd.DataFrame:
    """固い型のレースで、ほかの条件は決まりのとおりに選んだ馬（除いた側の成績を見るため）。"""
    closed = table[table["race_id"].map(tally.top_chances(table)) >= race_kind.FIRM_LINE]
    return tally.picked(closed, RULE.line, RULE.chance_min, RULE.stay)


def data_section(title: str, note: str, table: pd.DataFrame) -> list[str]:
    picks = tally.by_rule(table, RULE)
    races = table.loc[table["period"] != "", "race_id"].nunique()
    side = row_of("固い型のレースの側（除いた側）", firm_side(table)[lambda rows: rows["period"] != ""], races)
    return [f"## {title}", "", f"{note}数えたレース {races:,}。", "",
            "### 決まりの成績（期間ごと）", "", *lines_of([*by_period(table, picks), side], HEAD),
            "### 条件を1つずつ足したとき・外したとき", "", *periods_wide(table, [(name, tally.by_rule(table, rule)) for name, rule in near_shapes()]),
            "### 線と確率の下限を動かしたとき", "", *periods_wide(table, [(name, tally.by_rule(table, rule)) for name, rule in moved_shapes()])]


def venue_names(table: pd.DataFrame) -> pd.Series:
    return table.drop_duplicates("race_id").set_index("race_id")["venue"].astype(str).map(LOCAL_VENUE_NAMES)


def buy_times() -> list[str]:
    """買う時刻（発走の何分前の発表か）を替えたとき。南関東の作り直した表。"""
    base_table = tally.load(base.SOUTH)
    return ["### 買う時刻を替えたとき（発走の何分前の発表か）", "", *periods_wide(base_table, [(f"{minutes} 分前", tally.by_rule(tally.load(base.SOUTH, minutes), RULE)) for minutes in BUY_MINUTES])]


def money(title: str, picks: pd.DataFrame) -> dict:
    """単勝と複勝を ``STAKE`` 円ずつ買ったときの、お金の動き（月ごと・日ごと）。"""
    live = picks[~picks["refund"] & (picks["period"] != "")].assign(gain=lambda rows: (rows["back"] + rows["place_back"] - 2) * STAKE, month=lambda rows: rows["date"].astype(str).str[:7])
    months, days = live.groupby("month")["gain"].sum(), live.groupby("date")["gain"].sum().sort_index()
    total = days.cumsum()
    return {"データ": title, "買った額": int(2 * STAKE * len(live)), "利益": int(live["gain"].sum()), "月の数": len(months), "黒字の月": int((months > 0).sum()), "いちばん悪い月": int(months.min()),
            "いちばん大きい落ち込み": int((total - total.cummax()).min()), "買う馬のいる日": len(days), "1日の頭のまん中": float(live.groupby("date").size().median()), "黒字の日の割合": f"{(days > 0).mean():.0%}"}


def choose_early(table: pd.DataFrame) -> list[tuple[AimRule, float]]:
    """前の半分の期間（``EARLY``）の成績（単勝＋複勝の回収率）の良い順に並べた形。どの期間にも ``ENOUGH`` 頭いる形だけ。"""
    scored = []
    for line, chance, stay, open_only in itertools.product(*GRID):
        rule = AimRule(line, chance, "", stay=stay, open_only=open_only)
        live = tally.by_rule(table, rule)[lambda rows: ~rows["refund"]]
        early = live[live["period"].isin(EARLY)]
        if early.groupby("period").size().reindex(EARLY).fillna(0).min() < ENOUGH:
            continue
        scored.append((rule, float((early["back"].mean() + early["place_back"].mean()) / 2)))
    return sorted(scored, key=lambda item: -item[1])


def chosen_early(south: pd.DataFrame, other: pd.DataFrame) -> list[str]:
    """前の半分の期間だけで形を選んで、後ろの半分と対象外で数える。"""
    ranked = choose_early(south)
    rows = []
    for order, (rule, early) in enumerate(ranked[:5], start=1):
        late = tally.by_rule(south, rule)[lambda found: found["period"].isin(LATE)]
        away = tally.by_rule(other, rule)[lambda found: found["period"] != ""]
        late_row, away_row = row_of("", late, 1), row_of("", away, 1)
        rows.append({"前の半分での順": order, "形": shape_name(rule), "前の半分 単勝＋複勝": early, "後ろの半分 頭": late_row["頭"], "後ろの半分 単勝": late_row["単勝"], "後ろの半分 複勝": late_row["複勝"],
                     "対象外 頭": away_row["頭"], "対象外 単勝": away_row["単勝"], "対象外 複勝": away_row["複勝"]})
    every = [(tally.by_rule(south, rule)[lambda found: found["period"].isin(LATE) & ~found["refund"]], tally.by_rule(other, rule)[lambda found: (found["period"] != "") & ~found["refund"]]) for rule, _ in ranked]
    middle = {"前の半分での順": "全部の形のまん中", "形": f"{len(ranked)} 通り", "後ろの半分 単勝": float(np.median([late["back"].mean() for late, _ in every])), "後ろの半分 複勝": float(np.median([late["place_back"].mean() for late, _ in every])),
              "対象外 単勝": float(np.median([away["back"].mean() for _, away in every])), "対象外 複勝": float(np.median([away["place_back"].mean() for _, away in every]))}
    head = ["前の半分での順", "形", "前の半分 単勝＋複勝", "後ろの半分 頭", "後ろの半分 単勝", "後ろの半分 複勝", "対象外 頭", "対象外 単勝", "対象外 複勝"]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(cell(name.rsplit(" ", 1)[-1], row.get(name)) for name in head) + " |" for row in [*rows, middle]]
    return ["## 形を選ぶ確かめ（前の半分の期間だけで選んで、残りで数える）", "",
            f"線 {GRID[0]}・確率の下限 {GRID[1]}・オッズの動きの条件の有無・固い型を除くかの組み合わせを、南関東の作り直した表の {'・'.join(EARLY)} の成績（単勝＋複勝の回収率）だけで並べ、"
            f"上から5つを、選ぶのに使っていない期間（南関東の {'・'.join(LATE)} と、対象外の全部）で数えた。どの期間にも {ENOUGH} 頭いる形だけ。", "", *out, ""]


def rules() -> list[str]:
    return ["# 狙い馬の買い目（南関東の単勝の狙い馬の、単勝と複勝）の成績", "",
            "締め切りの見立ての期待値 = 予想の勝つ確率 × 買う時刻の単勝オッズ × exp(締め切りまでのオッズの動きの予想)。",
            f"決まり（notice/close_value.py）: 固い型でないレースで、この値が {RULE.line:g} 以上・予想の勝つ確率が {RULE.chance_min:.0%} 以上・オッズの動きの予想が {RULE.stay:g} 以上（下がらない見込み）の馬のうち、いちばん高い馬（1レース1頭）。",
            f"その馬の{'・'.join(RULE.tickets)}を {STAKE} 円ずつ買う。固い型 = 勝つ確率1位の馬の確率が {race_kind.FIRM_LINE:.0%} 以上のレース（notice/race_kind.py）。", "",
            f"ここの数字は、この決まりを南関東の4場の全部に当てたときのもの。通知は、{close_value.OI}のレースにだけ、{close_value.OI}だけの決まりを使う"
            "（この決まりでは、4場のうち大井だけ、単勝の回収率が低いため。確かめと、通知と同じ決まりでの4場の合計は 大井の狙い馬.md）。", "",
            "- 回収率は、同じ額ずつ買ったとき。返還の馬は数えない。除5・除10 は、単勝の払戻の大きい 5 件・10 件を除いた回収率。単勝＋複勝は、2つを同じ額ずつ買ったときの回収率。",
            "- 見込みの当たりは、選んだ馬の予想の勝つ確率の合計。当たりの数がこれに近ければ、予想の確率は合っている。",
            "- 幅は、開催日を入れ替えて 2,000 回数え直した 95% の幅。",
            "- 決まりの条件（確率の下限・オッズの動きの条件・固い型を除く）は、下の3つのデータの全部を見てから選んだ（選ぶのに使っていない期間が無い）。これからの成績は、ここの数字より下がる見込み。"
            "選ぶのに使っていない期間での値は、最後の節「形を選ぶ確かめ」。", ""]


def main() -> None:
    south, board, other = tally.load(base.SOUTH), south_seen.board(), tally.load(base.OTHER)
    south_picks, board_picks, other_picks = (tally.by_rule(table, RULE) for table in (south, board, other))
    cash = [money("南関東の作り直した表（2022 年〜）", south_picks), money("南関東の盤（2024 年 7 月〜）", board_picks), money("対象外（2024 年〜）", other_picks)]
    lines = [*rules(),
             *data_section("南関東: 元ファイルから作り直した表（2022 年〜）", "先生の形は決めた方式と同じ（全場と南関東の平均）。固い型かは、予想の勝つ確率で決める。", south),
             *buy_times(),
             "### 競馬場ごと", "", *lines_of(by_group(south, south_picks, venue_names(south), "競馬場"), ["競馬場", *HEAD[1:]]),
             "### レースの型ごと（固い型は除いてある）", "", *lines_of(by_group(south, south_picks, tally.kinds(south), "型"), ["型", *HEAD[1:]]),
             *data_section("南関東: 通知の計算と同じ値（決めた方式が保存した盤。2024 年 7 月〜）", "オッズが古くて買わないレースは入らない。固い型かは、通知と同じ勝つ確率（決めた方式が判断に渡した確率）で決める。", board),
             *data_section("別のレースでの確かめ（4対象でない全競馬場のレース。2024 年〜）", "2024 年のオッズの動きの予想は、すぐ後ろの1年で学んだもの（時間の順が逆）。2025・2026 年は、それより前だけで学んだもの。固い型かは、予想の勝つ確率で決める。", other),
             "### 競馬場ごと", "", *lines_of(by_group(other, other_picks, venue_names(other), "競馬場"), ["競馬場", *HEAD[1:]]),
             f"## 単勝と複勝を {STAKE} 円ずつ買ったときの、お金の動き", "", *lines_of(cash, list(cash[0])),
             *chosen_early(south, other)]
    OUT.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"書いた: {OUT}")


if __name__ == "__main__":
    main()
