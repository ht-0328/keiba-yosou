"""単勝の狙い馬の選び方の成績を、報告（単勝の探索/単勝の狙い馬.md）に書く。

    PYTHONUTF8=1 .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/single/s05_report.py" < /dev/null

読むのは s01〜s03 が作った表と、決めた方式が保存した盤・買い目だけ（学習しない・元DB を読まない）。
- 南関東 … 作り直した表（2022 年〜）と、通知と同じ値（盤。2024 年 7 月〜）の両方で数える。
- 対象外（4対象でない全競馬場のレース。2024 年〜）… 同じ選び方が、別のレースでも成り立つかの確かめ。
- 高知ファイナル・交流重賞 … 試した形と、その形を対象外のレースに当てた確かめ。
- 高知ファイナル・交流重賞 … 通知に入れた形を、発走前に作れる材料だけで作り直した表（s03_teacher.py の「通知の形」）で数える。
"""

from __future__ import annotations

import pandas as pd

import aimed_record
import places
import south_seen
import tally

import base  # noqa: E402
import close_value  # noqa: E402
import race_kind  # noqa: E402

from 共通.codes import LOCAL_VENUE_NAMES  # noqa: E402

OUT = places.FOLDER / "単勝の狙い馬.md"
ALL = "全部"
LINES = (1.2, 1.3, 1.4)
BUY_MINUTES = (12, 14, 17, 20)
FORMS = ("both", "all", "south")
#: 高知ファイナルと交流重賞で試した形（名前, 期待値の線, 確率の下限, オッズの動きの予想の下限）。
KOCHI_SHAPE = ("期待値 1.0 以上・確率 3% 以上・オッズが下がらない見込み", 1.0, 0.03, 0.0)
GRADED_SHAPES = (("期待値 1.0 以上・確率 10% 以上", 1.0, 0.10, None), ("期待値 1.0 以上・確率 15% 以上", 1.0, 0.15, None))
#: この報告が数える南関東の形（期待値の線だけ。通知の決まりは、これに条件を足したもので、確かめは s06_aimed_bets.py）。
SOUTH_SHAPE = (f"期待値 {close_value.LINE:g} 以上", close_value.LINE, tally.BASE_CHANCE, None)
#: 通知に入れた形と並べる、確率の線（対象ごと）。
NEAR_CHANCES = {base.KOCHI_FINAL: (0.03, 0.05, 0.10), base.GRADED: (0.05, 0.10, 0.15)}
#: 通知に入れた形の説明（先生の形・頭数）。
NOTICE_WORDS = {base.KOCHI_FINAL: "先生は全場で学んだもの。", base.GRADED: "先生は、全場で学んだものと南関東で学んだものの平均（2020・2021 年は、南関東で学んだ先生が無いので、全場で学んだものだけ）。年に約 10 頭しかいない。"}
SINGLE = "単勝"
PERCENT = ("購入率", "勝率", "回収率", "除5", "除10", "幅の下", "幅の上")
HEAD = ["期間", "頭", "購入率", "当たり", "見込みの当たり", "勝率", "回収率", "除5", "除10", "幅の下", "幅の上", "買う時刻のオッズ", "平均人気", "最大連敗"]


def cell(name: str, value: object) -> str:
    if value is None or value != value:
        return "－"
    if name in PERCENT:
        return f"{value:.1%}"
    return f"{value:,.1f}" if isinstance(value, float) else f"{value:,}" if isinstance(value, int) else str(value)


def lines_of(rows: list[dict], head: list[str]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(cell(name, row.get(name)) for name in head) + " |" for row in rows), ""]


def row_of(name: str, picks: pd.DataFrame, races: int) -> dict:
    found = tally.stats(picks, races)
    low, high = tally.interval(picks) if found["頭"] >= 30 else (None, None)
    return {"期間": name, **found, "幅の下": low, "幅の上": high}


def race_counts(table: pd.DataFrame) -> pd.Series:
    """期間ごとのレースの数（期間の古い順。どの期間にも入らないレースは数えない）。"""
    races = table[table["period"] != ""].drop_duplicates("race_id")
    return races.groupby("period").size()[races.groupby("period")["date"].min().sort_values().index]


def by_period(table: pd.DataFrame, picks: pd.DataFrame) -> list[dict]:
    """期間ごとと、全部の成績。"""
    counts = race_counts(table)
    rows = [row_of(name, picks[picks["period"] == name], int(counts[name])) for name in counts.index]
    return [*rows, row_of(ALL, picks[picks["period"] != ""], int(counts.sum()))]


def by_group(table: pd.DataFrame, picks: pd.DataFrame, groups: pd.Series, title: str) -> list[dict]:
    """レースの分け方（race_id → 名前）ごとの成績。"""
    counts = groups.value_counts()
    names = picks["race_id"].map(groups)
    return [{title: row.pop("期間"), **row} for row in (row_of(str(name), picks[names == name], int(counts[name])) for name in sorted(counts.index))]


def wide(table: pd.DataFrame, shapes: list[tuple[str, pd.DataFrame]]) -> list[str]:
    """形ごとに1行。期間ごとの頭数と回収率を横に並べる。"""
    counts = race_counts(table)
    periods = list(counts.index)
    rows = []
    for title, picks in shapes:
        whole = row_of(ALL, picks[picks["period"] != ""], int(counts[periods].sum()))
        row = {"形": title} | {f"{name} {key}": tally.stats(picks[picks["period"] == name], int(counts[name])).get(key) for name in periods for key in ("頭", "回収率")}
        rows.append(row | {f"{ALL} {key}": whole.get(key) for key in ("頭", "回収率", "除5", "当たり", "見込みの当たり", "幅の下", "幅の上")})
    head = ["形", *(f"{name} {key}" for name in periods for key in ("頭", "回収率")), *(f"{ALL} {key}" for key in ("頭", "回収率", "除5", "当たり", "見込みの当たり", "幅の下", "幅の上"))]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return [*out, *("| " + " | ".join(cell(name.rsplit(" ", 1)[-1], row.get(name)) for name in head) + " |" for row in rows), ""]


def shape(table: pd.DataFrame, spec: tuple) -> tuple[str, pd.DataFrame]:
    title, line, chance, stay = spec
    return title, tally.picked(table, line, chance, stay)


def south_rebuilt() -> list[str]:
    table = tally.load(base.SOUTH)
    picks = tally.picked(table)
    out = ["## 南関東: 元ファイルから作り直した表（2022 年〜）", "", f"先生の形は決めた方式と同じ（全場と南関東の平均）。買う時刻は発走 {places.MINUTES} 分前の発表。数えたレース {table['race_id'].nunique():,}。", "",
           f"### 線 {close_value.LINE:g} の成績（期間ごと）", "", *lines_of(by_period(table, picks), HEAD),
           "### 線を動かしたとき", "", *wide(table, [(f"期待値 {line:g} 以上", tally.picked(table, line)) for line in LINES]),
           "### 先生の形を替えたとき", "", *wide(table, [(form, tally.picked(tally.load(base.SOUTH, form=form))) for form in FORMS]),
           "### 買う時刻を替えたとき（発走の何分前の発表か）", "", *wide(table, [(f"{minutes} 分前", tally.picked(tally.load(base.SOUTH, minutes))) for minutes in BUY_MINUTES]),
           "### レースの型ごと", "", *lines_of(by_group(table, picks, tally.kinds(table), "型"), ["型", *HEAD[1:]]),
           "### 競馬場ごと", "", *lines_of(by_group(table, picks, table.drop_duplicates("race_id").set_index("race_id")["venue"].astype(str).map(LOCAL_VENUE_NAMES), "競馬場"), ["競馬場", *HEAD[1:]])]
    return out


def own_singles() -> set[tuple[str, int]]:
    """決めた方式が単勝を買った馬（保存済みの買い目から）。"""
    paths = [base.DATA / f"bets-{base.SOUTH}-{name}-K{places.MINUTES}.parquet" for name in base.PERIODS[base.SOUTH]]
    bets = pd.concat([pd.read_parquet(path, columns=["race_id", "ticket", "a"]) for path in paths])
    return {(race, int(number)) for race, number in bets.loc[bets["ticket"] == SINGLE, ["race_id", "a"]].itertuples(index=False)}


def overlap(table: pd.DataFrame, picks: pd.DataFrame) -> list[str]:
    """決めた方式の単勝と、単勝の狙い馬の重なり。"""
    singles = own_singles()
    aimed = set(zip(picks["race_id"], picks["horse_no"]))
    keys = list(zip(table["race_id"], table["horse_no"]))
    own = table[[key in singles for key in keys]]
    groups = (("決めた方式の単勝の全部", own), ("両方（同じ馬）", own[[key in aimed for key in zip(own["race_id"], own["horse_no"])]]),
              ("決めた方式の単勝だけ（狙い馬でない）", own[[key not in aimed for key in zip(own["race_id"], own["horse_no"])]]),
              ("単勝の狙い馬だけ（決めた方式は単勝を買わない）", picks[[key not in singles for key in zip(picks["race_id"], picks["horse_no"])]]))
    return wide(table, list(groups))


def south_live() -> list[str]:
    table = south_seen.board()
    picks = tally.picked(table)
    return ["## 南関東: 通知の計算と同じ値（決めた方式が保存した盤。2024 年 7 月〜）", "", f"数えたレース {table['race_id'].nunique():,}（オッズが古くて買わないレースは入らない）。", "",
            f"### 線 {close_value.LINE:g} の成績（期間ごと）", "", *lines_of(by_period(table, picks), HEAD),
            "### 線を動かしたとき", "", *wide(table, [(f"期待値 {line:g} 以上", tally.picked(table, line)) for line in LINES]),
            "### レースの型ごと", "", *lines_of(by_group(table, picks, tally.kinds(table), "型"), ["型", *HEAD[1:]]),
            "### 決めた方式の単勝との重なり", "", *overlap(table, picks)]


def other_races() -> list[str]:
    out = ["## 別のレースでの確かめ（4対象でない全競馬場のレース。2024 年〜）", "",
           "2024 年のオッズの動きの予想は、すぐ後ろの1年で学んだもの（時間の順が逆）。2025・2026 年は、それより前だけで学んだもの。", ""]
    specs = (SOUTH_SHAPE, KOCHI_SHAPE, *GRADED_SHAPES)
    for form in FORMS[:2]:
        table = tally.load(base.OTHER, form=form)
        venues = table["venue"].astype(str).map(LOCAL_VENUE_NAMES)
        out += [f"### 先生の形 {form}・全競馬場（{table['race_id'].nunique():,} レース）", "", *wide(table, [shape(table, spec) for spec in specs])]
        for title, line, chance, stay in (SOUTH_SHAPE, KOCHI_SHAPE):
            out += [f"### 先生の形 {form}・競馬場ごと（{title}）", ""]
            rows = [(name, tally.picked(table[venues == name], line, chance, stay)) for name in sorted(venues.unique())]
            out += wide(table, rows)
    return out


def small(target: str, specs: tuple) -> list[str]:
    table = tally.load(target, form="all")
    return [f"## {target}: 試した形（先生は全場で学んだもの）", "", f"数えたレース {table['race_id'].nunique():,}。期間は、どれも4対象の研究がもう見た期間（形は、全部の期間を見てから選んだ）。", "",
            *wide(table, [shape(table, spec) for spec in specs]),
            "### 買う時刻を替えたとき", "", *wide(table, [(f"{title}・{minutes} 分前", tally.picked(tally.load(target, minutes, "all"), line, chance, stay)) for title, line, chance, stay in specs for minutes in BUY_MINUTES])]


def notice_shape(target: str) -> list[str]:
    """高知ファイナル・交流重賞の、通知に入れた形。似た形（確率の線・オッズの動きの条件を変えたもの）も並べる（選んだ形だけが良く見えていないかを見るため）。"""
    rule = close_value.RULES[target]
    table = aimed_record.table_of(target)
    stays = (rule.stay, None) if rule.stay is not None else (None, 0.0)
    drift = f"・オッズの動きの予想が {rule.stay:g} 以上（下がらない見込み）" if rule.stay is not None else ""
    near = [(f"確率 {chance:.0%} 以上・オッズの動きの条件{'あり' if stay is not None else 'なし'}", tally.picked(table, rule.line, chance, stay)) for chance in NEAR_CHANCES[target] for stay in stays]
    return [f"## {target}: 通知に入れた形（発走前に作れる材料だけで作り直した表）", "",
            f"締め切りの見立ての期待値が {rule.line:g} 以上・予想の勝つ確率が {rule.chance_min:.0%} 以上{drift}の馬のうち、いちばん高い馬。{NOTICE_WORDS[target]}",
            "発走前の通知は、馬連の時系列と、能力の予想の1つ（lgb_rank）を持たないので、その列を空にして学び、空にして数えた。",
            "この形は、2020 年からの全部の年の結果を見てから選んだ（選ぶのに使っていない期間が無い）。これからの成績は、ここの数字より下がる見込み。", "",
            "### 成績（期間ごと）", "", *lines_of(by_period(table, aimed_record.picks_of(target)), HEAD),
            "### 似た形（確率の線・オッズの動きの条件を変えたとき）", "", *wide(table, near)]


def rules() -> list[str]:
    return ["# 単勝の狙い馬（締め切りの見立ての期待値で選ぶ）の成績", "",
            "締め切りの見立ての期待値 = 予想の勝つ確率 × 買う時刻の単勝オッズ × exp(締め切りまでのオッズの動きの予想)。",
            f"ここで数える南関東の形 = この値が {close_value.LINE:g} 以上の馬のうち、レースの中でいちばん高い馬（予想の勝つ確率 {tally.BASE_CHANCE:.0%} 以上の馬だけ）。"
            "南関東の通知の決まり（notice/close_value.py）は、これに条件を足したもの（確かめは 狙い馬の買い目.md）。",
            f"{base.KOCHI_FINAL}の決まりは別（線が低く、確率とオッズの動きの条件が付く。下の「{base.KOCHI_FINAL}: 通知に入れた形」）。{base.GRADED}の決まりも別（下の「{base.GRADED}: 通知に入れた形」）。", "",
            "- 回収率は、単勝を同じ額ずつ買ったとき。返還の馬は数えない。除5・除10 は、払戻の大きい 5 件・10 件を除いた回収率。",
            "- 見込みの当たりは、選んだ馬の予想の勝つ確率の合計。当たりの数がこれに近ければ、予想の確率は合っている。",
            "- 幅は、開催日を入れ替えて 2,000 回数え直した 95% の幅。",
            f"- レースの型の線は通知と同じ（{race_kind.FIRM} = 予想の勝つ確率1位が {race_kind.FIRM_LINE:.0%} 以上 など。notice/race_kind.py）。", ""]


def main() -> None:
    lines = [*rules(), *south_rebuilt(), *south_live(), *other_races(), *small(base.KOCHI_FINAL, (KOCHI_SHAPE, SOUTH_SHAPE)), *notice_shape(base.KOCHI_FINAL), *small(base.GRADED, (*GRADED_SHAPES, SOUTH_SHAPE)), *notice_shape(base.GRADED)]
    OUT.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"書いた: {OUT}")


if __name__ == "__main__":
    main()
