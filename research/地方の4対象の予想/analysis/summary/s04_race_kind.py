"""レースの型（固い・高配当狙い・混戦）ごとに ◎ の決め方を変えたときの成績の表を書く（4対象）。

    PYTHONUTF8=1 .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/summary/s04_race_kind.py" < /dev/null

対象ごとの馬の表（印の比べ/horses-<対象>.parquet。作るのは top_pick_<対象>.py）と、保存済みの決めた方式の買い目（data/bets-<対象>-<期間>-K14.parquet。買ったレースを知るためだけに読む）から、
型の決まり（notice/race_kind.py。通知と同じ部品）で ◎ を1頭ずつ選び、成績を 印の比べ/レースの型.md に書く。
通知に添える「◎ の単勝の過去の成績」（型 × 単勝も買ったか）は data/notice-top-single.json に書く（読むのは notice/top_single.py）。学習しない・元DB を読まない・研究の表を作り直さない。
南関東と高知ファイナルは、通知と同じく、単勝の狙い馬（notice/close_value.py。南関東は決めた方式が保存した盤、高知ファイナルは通知で作れる形の表から選ぶ）のいるレースでは、その馬を「期待値で選んだ馬」にする。
狙い馬の選び方そのものの成績（single/aimed_record.py）も、同じファイルに書く。型ごとの ◎ の成績には、狙い馬でない ◎ だけを数える。

線（固いの線・高配当狙いの線）は「作る」「選ぶ」の期間の成績で決めた。「最後」の期間は確かめにだけ使う。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1]
for folder in (ANALYSIS, ANALYSIS / "notice", ANALYSIS / "single", Path(__file__).resolve().parent):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import aimed_record  # noqa: E402
import base  # noqa: E402
import close_value  # noqa: E402
import race_kind  # noqa: E402
import s03_top_pick  # noqa: E402
import south_seen  # noqa: E402
import tally  # noqa: E402
import top_pick  # noqa: E402
import top_single  # noqa: E402

FOLDER = base.REPORTS / "印の比べ"
OUT = FOLDER / "レースの型.md"
#: 馬の表を作ったときの買う時刻（発走の何分前の発表か）。
MINUTES = 14
BY_TYPE, LIKELIEST = "レースごとに変える", "全部 勝つ確率1位"
WAYS = (BY_TYPE, LIKELIEST, top_pick.LIVE, top_pick.FAVORITE)
DECIDED, LAST = "作る＋選ぶ", "最後"
SPANS = ((DECIDED, ("作る", "選ぶ")), (LAST, ("最後",)), (top_pick.ALL, ("作る", "選ぶ", "最後")))
FIRM_LINES, BIG_LINES = (0.30, 0.35, 0.40, 0.45, 0.50), (0.40, 0.45, 0.50, 0.55, 0.60)
HEAD = ["選び方", "期間", "レース", "勝率", "連対率", "複勝率", "単勝の回収率", "複勝の回収率", "単勝の回収率（高い払戻の上位5件を除く）", "平均人気", "1番人気の割合"]
TYPE_HEAD = ["型", "選び方", "期間", "レース", "勝率", "複勝率", "単勝の回収率", "複勝の回収率", "単勝の回収率（高い払戻の上位5件を除く）", "平均人気", "1番人気の割合"]
LINE_HEAD = ["線", "期間", "固いの割合", "高配当狙いの割合", "勝率", "複勝率", "単勝の回収率", "単勝の回収率（高い払戻の上位5件を除く）"]
ALL_HEAD = ["対象", *HEAD]


def bought(target: str) -> set[str]:
    """決めた方式が買ったレース（保存済みの買い目から）。"""
    paths = [base.DATA / f"bets-{target}-{name}-K{MINUTES}.parquet" for name in base.PERIODS[target]]
    return set(pd.concat([pd.read_parquet(path, columns=["race_id"]) for path in paths])["race_id"])


def singles(target: str) -> set[tuple[str, int]]:
    """決めた方式が単勝を買った馬（race_id, 馬番）。保存済みの買い目から。"""
    paths = [base.DATA / f"bets-{target}-{name}-K{MINUTES}.parquet" for name in base.PERIODS[target]]
    bets = pd.concat([pd.read_parquet(path, columns=["race_id", "ticket", "a"]) for path in paths])
    return {(race, int(number)) for race, number in bets.loc[bets["ticket"] == top_single.SINGLE, ["race_id", "a"]].itertuples(index=False)}


#: 単勝の狙い馬のある対象。
AIMED_TARGETS = tuple(close_value.RULES)


def aimed_picks(target: str) -> dict[str, int]:
    """単勝の狙い馬（race_id → 馬番）。南関東は、通知の計算と同じ値（決めた方式が保存した盤）から選ぶ。高知ファイナルと交流重賞は、通知で作れる形の表から選ぶ。"""
    if target == base.SOUTH:
        found = tally.by_rules(south_seen.board(), base.SOUTH)          # 大井は大井の決まり、ほかは南関東の決まり
        return dict(zip(found["race_id"], found["horse_no"].astype(int)))
    if target in aimed_record.REBUILT:
        found = aimed_record.picks_of(target)
        return dict(zip(found["race_id"], found["horse_no"].astype(int)))
    return {}


def aimed_records(target: str) -> dict[str, list[dict[str, float | str]]]:
    """狙い馬の選び方の成績（単勝と、複勝も買う対象は複勝）。狙い馬の無い対象は空。

    競馬場だけの決まりのある対象（南関東の大井）は、決まりごとに分けて持つ（名前は top_single.aimed_key）。
    """
    if target not in AIMED_TARGETS:
        return {}
    found = {}
    for code, rule in close_value.rules_of(target).items():
        place = aimed_record.place_spans(target, code)
        found |= {top_single.aimed_key(top_single.AIMED, rule.place): aimed_record.spans(target, code)}
        found |= {top_single.aimed_key(top_single.AIMED_PLACE, rule.place): place} if place else {}
    return found


def prepared(horses: pd.DataFrame, races: set[str], by_value: bool, single: frozenset[tuple[str, int]] | set[tuple[str, int]] = frozenset(),
             aimed: dict[str, int] | None = None) -> pd.DataFrame:
    """馬の表に、型の決まりに渡す列（rank・p・own）と、単勝を買った馬か（single）・単勝の狙い馬か（aimed）を足す。

    own は「期待値で選んだ馬」。単勝の狙い馬のいるレースではその馬、いないレースでは、決めた方式が買ったレースの ◎（買う馬。``by_value`` が偽の対象には無い）。
    狙い馬が走らなかったレース（馬の表に、その馬がいない）は、狙い馬のいないレースとして扱う。
    """
    table = top_pick.usable(top_pick.ranked(horses))
    is_aimed = table["race_id"].map(aimed or {}) == table["horse_no"]
    live = (table["live_mark"] == top_pick.TOP_MARK) & table["race_id"].isin(races) & by_value
    own = is_aimed | (live & ~is_aimed.groupby(table["race_id"]).transform("any"))
    marked = [(race, int(number)) in single for race, number in zip(table["race_id"], table["horse_no"])]
    return table.assign(rank=table["pop"], p=table["p_mix"], own=own, single=marked, aimed=is_aimed)


def typed(table: pd.DataFrame, firm: float = race_kind.FIRM_LINE, big: float = race_kind.BIG_LINE) -> pd.DataFrame:
    """型の決まりで選んだ ◎（1レース1頭）。列 type が型。"""
    found = race_kind.judged(table, firm, big)
    rows = table.merge(found[["name", "top"]].rename(columns={"name": "type"}), left_on="race_id", right_index=True)
    return rows[rows["horse_no"] == rows["top"]].drop(columns="top").reset_index(drop=True)


def picks(table: pd.DataFrame) -> pd.DataFrame:
    """比べる選び方ごとの ◎。どれにも、そのレースの型（type）を付ける。"""
    mine = typed(table)
    kinds = mine.set_index("race_id")["type"]
    others = [top_pick.best(table, "p_mix").assign(way=LIKELIEST), table[table["live_mark"] == top_pick.TOP_MARK].drop_duplicates("race_id").assign(way=top_pick.LIVE),
              table[table["pop"] == 1].assign(way=top_pick.FAVORITE)]
    return pd.concat([mine.assign(way=BY_TYPE), *(rows.assign(type=rows["race_id"].map(kinds)) for rows in others)], ignore_index=True)


def through(picked: pd.DataFrame) -> pd.DataFrame:
    """選び方 × 期間の、通しの成績。"""
    return pd.DataFrame([{"選び方": way, "期間": span, **top_pick.score(picked[(picked["way"] == way) & picked["period"].isin(periods)])} for way in WAYS for span, periods in SPANS])


def by_type(picked: pd.DataFrame) -> pd.DataFrame:
    """型 × 選び方 × 期間の成績（同じレースで比べる）。"""
    out = []
    for name in race_kind.NAMES:
        for way in WAYS:
            for span, periods in SPANS:
                rows = picked[(picked["type"] == name) & (picked["way"] == way) & picked["period"].isin(periods)]
                if len(rows):
                    out.append({"型": name, "選び方": way, "期間": span, **top_pick.score(rows)})
    return pd.DataFrame(out)


def shares(picked: pd.DataFrame, table: pd.DataFrame) -> list[str]:
    """型ごとの、レースの割合と、実際に 4番人気以下が勝った割合（合計の期間）。"""
    mine = picked[picked["way"] == BY_TYPE].set_index("race_id")
    winners = table[table["finish"] == 1].drop_duplicates("race_id").set_index("race_id")
    lines = ["| 型 | レース | 割合 | 実際に 4番人気以下が勝った割合 | ◎ を決めた方式の買う馬にした割合 |", "|---|---|---|---|---|"]
    for name in race_kind.NAMES:
        rows = mine[mine["type"] == name]
        if rows.empty:
            continue
        won = winners.loc[winners.index.intersection(rows.index)]
        lines.append(f"| {name} | {len(rows):,} | {len(rows) / len(mine):.1%} | {(won['pop'] >= race_kind.HOLE_RANK).mean():.1%} | {rows['own'].mean():.1%} |")
    return lines


def moved(table: pd.DataFrame) -> pd.DataFrame:
    """線を1つずつ動かしたときの、通しの成績（もう一方の線は決めた値のまま）。"""
    out = []
    for label, firm, big in [*((f"固い {line:.2f}", line, race_kind.BIG_LINE) for line in FIRM_LINES), *((f"高配当狙い {line:.2f}", race_kind.FIRM_LINE, line) for line in BIG_LINES)]:
        mine = typed(table, firm, big)
        for span, periods in SPANS[:2]:
            rows = mine[mine["period"].isin(periods)]
            out.append({"線": label, "期間": span, "固いの割合": (rows["type"] == race_kind.FIRM).mean(), "高配当狙いの割合": (rows["type"] == race_kind.BIG).mean(), **top_pick.score(rows)})
    return pd.DataFrame(out)


#: 通知に出す期間の名前（線を決めた期間と、確かめにだけ使った期間）。
SPAN_NAMES = {DECIDED: "線を決めた期間", LAST: "確かめの期間"}


def single_records(picked: pd.DataFrame) -> dict[str, list[dict[str, float | str]]]:
    """◎ の単勝の過去の成績（通知に添える値）。型 × 決めた方式がその馬の単勝を買ったか、で分ける。単勝の狙い馬の ◎ は数えない（その成績は、狙い馬の行が言う）。"""
    mine, out = picked[picked["way"] == BY_TYPE], {}
    for name in race_kind.NAMES:
        for with_single in (True, False):
            rows = mine[(mine["type"] == name) & (mine["single"] == with_single) & ~mine["aimed"]]
            spans = []
            for span, periods in SPANS[:2]:
                scored = top_pick.score(rows[rows["period"].isin(periods)])
                spans.append({"name": SPAN_NAMES[span], "count": int(scored["レース"]), "rate": scored.get("単勝の回収率", float("nan")), "hit": scored.get("勝率", float("nan")),
                              "without5": scored.get("単勝の回収率（高い払戻の上位5件を除く）", float("nan"))})
            out[top_single.key(name, with_single)] = spans
    return out


def single_table(records: dict[str, list[dict[str, float | str]]]) -> list[str]:
    lines = ["| ◎ | 期間 | 頭数 | 勝率 | 単勝の回収率 | 高い払戻の上位5件を除く | 言えること |", "|---|---|---|---|---|---|---|"]
    for name, spans in records.items():
        if not all(span["count"] for span in spans):
            continue
        for span in spans:
            lines.append(f"| {name} | {span['name']} | {span['count']:,} | {s03_top_pick.percent(span['hit'])} | {s03_top_pick.percent(span['rate'])} | {s03_top_pick.percent(span['without5'])} | {top_single.verdict(spans)} |")
    return lines


def cell(name: str, row: pd.Series) -> str:
    return s03_top_pick.percent(row[name]) if name in ("固いの割合", "高配当狙いの割合") else s03_top_pick.cell(name, row)


def table_of(rows: pd.DataFrame, head: list[str]) -> list[str]:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return lines + ["| " + " | ".join(cell(name, row) for name in head) + " |" for _, row in rows.iterrows()]


def section(target: str, table: pd.DataFrame, picked: pd.DataFrame) -> list[str]:
    return [f"## {target}", "", f"数えたレース {table['race_id'].nunique():,}。", "", "### 型ごとのレースの数", "", *shares(picked, table), "",
            "### ◎ の単勝を買ってよいか（型 × 決めた方式がその馬の単勝も買ったか）", "", *single_table(single_records(picked)), "",
            "### 通しの成績", "", *table_of(through(picked), HEAD), "", "### 型ごとの成績（同じレースで比べる）", "", *table_of(by_type(picked), TYPE_HEAD), "",
            "### 線を動かしたとき（レースごとに変える選び方の、通しの成績）", "", *table_of(moved(table), LINE_HEAD), ""]


def rules() -> list[str]:
    return ["# レースの型ごとに ◎ の決め方を変えたときの成績", "",
            "◎ の決め方を、レースごとに変える（notice/race_kind.py。通知と同じ部品で数えた）。買う時刻は発走 14 分前。買い目は決めた方式のまま。", "",
            f"- 固い … 勝つ確率1位の馬の確率が {race_kind.FIRM_LINE:.0%} 以上。◎ は能力どおり（勝つ確率1位の馬）。",
            f"- 高配当狙い … 固くなくて、{race_kind.HOLE_RANK}番人気以下の馬の勝つ確率の合計が {race_kind.BIG_LINE:.0%} 以上で、人気馬に勝てそうな穴馬"
            f"（{race_kind.HOLE_RANK}番人気以下で、勝つ確率が1位の馬の {race_kind.NEAR:g} 倍以上）がいる。◎ はその穴馬"
            "（決めた方式の買う馬が穴馬ならその馬。そうでなければ、勝てそうな穴馬のうち期待値がいちばん高い馬）。",
            f"- 混戦 … 残り。◎ は期待値で選ぶ（決めた方式の買う馬。買う馬が無ければ、勝つ確率が1位の馬の {race_kind.NEAR:g} 倍以上の馬のうち、期待値がいちばん高い馬）。", "",
            f"勝つ確率は、市場と独自の予想を合わせたもの（馬の表の p_mix）。期待値は 勝つ確率 × 単勝オッズ。買う馬を期待値で選ばない{'・'.join(race_kind.NOT_BY_VALUE)}は、「買う馬」を使わずに期待値で選ぶ。",
            f"線は「{DECIDED}」の期間の成績で決めた。「{LAST}」の期間は確かめにだけ使う。回収率は 100 円ずつ買ったとき。",
            f"{base.SOUTH}は、{close_value.NAME}（単勝の狙い馬。{close_value.RULES[base.SOUTH].means}馬）のいるレースでは、その馬を「期待値で選んだ馬」にする"
            "（確かめは 単勝の探索/狙い馬の買い目.md）。「◎ の単勝を買ってよいか」の表の型ごとの行は、狙い馬でない ◎ だけを数えたもの。",
            f"{close_value.OI}のレースの狙い馬は、{close_value.OI}だけの決まりで選ぶ（{close_value.VENUE_RULES[(base.SOUTH, close_value.OI_CODE)].means}馬。確かめは 単勝の探索/大井の狙い馬.md）。",
            f"{base.KOCHI_FINAL}も、単勝の狙い馬（{close_value.RULES[base.KOCHI_FINAL].means}馬）のいるレースでは、その馬を「期待値で選んだ馬」にする。{base.GRADED}も同じ（{close_value.RULES[base.GRADED].means}馬）。", ""]


def main() -> None:
    lines, whole, saved = rules(), [], {}
    for target in base.TARGETS:
        path = FOLDER / f"horses-{target}.parquet"
        if not path.exists():
            continue
        table = prepared(pd.read_parquet(path), bought(target), target not in race_kind.NOT_BY_VALUE, singles(target), aimed_picks(target))
        picked = picks(table)
        saved[target] = single_records(picked) | aimed_records(target)
        whole.append(through(picked).assign(対象=target))
        lines += section(target, table, picked)
    if whole:
        lines += ["## 4対象を並べる（通しの成績）", "", *table_of(pd.concat(whole, ignore_index=True), ALL_HEAD), ""]
    OUT.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    top_single.FILE.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(f"書いた: {OUT}")


if __name__ == "__main__":
    main()
