"""台帳を精算して、成績の表（並行記録/成績.md）を作り直す。

- 数えるのは台帳に書いてある買い目だけ。母数は、その方式・対象で台帳に書いたレース（買った・見送り・作れない の全部）。結果のまだ無いレースは、成績に入れずに数だけ出す。
- 対象ごとに、決めた方式・今の方式（実際の通知）・候補を並べる。記録が後から始まった候補には、決めた方式を同じレースだけで数えた行を添える。
- 決めた方式は、4対象の合計（3通りの数え方）・推奨度ごと・通常と代替ごと も出す。
- 発売の無い券種の買い目（今の方式の通知や候補が出すことがある）は、買えないので数えない。その点数を出す。
- 決めた方式の 14・12 分前と、届いた分の版（発走 10・8 分前に、実際に手元に届いていた発表で決めたもの）を、同じレースで比べた表も出す。
- 日数の少ないうちは、回収率の良し悪しを言えない。
"""

from __future__ import annotations

import json

import places
import arrived
import base
import common
import live_candidates
import live_notice
import money
import p09_compare
import pandas as pd
import report
from ledger import Ledger, summary
from race_record import FAILED

import decision

HEAD = ["方式", "分前", "初日", "レース", "結果待ち", "買った", "購入率", "見送り", "作れない", "代替", "平均点数", "的中率", "回収率", "95%の幅", "上位5件を除く", "購入額", "払戻額", "純利益"]
SMALL = ["対象", "分け方", "レース", "的中率", "回収率"]
RACE_YEN = 1000
SAME_RACES = "決めた方式（上の行と同じレースだけ）"
EMPTY = "記録の初日からあとに、この対象のレースがまだありません。"
NOTHING = ["－"] * 8
ARRIVED_HEAD = ["対象", "比べる組", "レース", "買い目が同じ", "買い目が違う", "届いた分が分からない", "同じ発表だった", "届いた発表が古い",
                "決めた方式の断面（発走の何分前。まん中・9割点）", "届いていた断面（同）"]


def sellable(table: pd.DataFrame, book: money.Book) -> tuple[pd.DataFrame, int]:
    """発売の無い券種の買い目を、買い目の無い行にした台帳と、その点数。結果のまだ無いレースの行は、そのまま（発売の表がまだ無い）。"""
    sold = book.sold[book.sold["sold"] == 1]
    on_sale, finished = set(zip(sold["race_id"], sold["ticket"])), set(book.payouts["race_id"])
    known = pd.Series([pair in on_sale for pair in zip(table["race_id"], table["券種"])], index=table.index, dtype=bool)
    bad = (table["券種"] != "") & table["race_id"].isin(finished) & ~known
    out = table.copy()
    out.loc[bad, ["券種", "a", "b", "c", "金額"]] = ["", 0, 0, 0, 0]
    return out, int(bad.sum())


def bets_of(rows: pd.DataFrame) -> pd.DataFrame:
    """台帳の行から、精算の部品に渡す買い目の表。"""
    held = rows[rows["券種"] != ""]
    return held.rename(columns={"券種": "ticket", "金額": "stake", "種類": "kind", "推奨度": "confidence"})[["race_id", "ticket", "a", "b", "c", "stake", "kind", "confidence"]].reset_index(drop=True)


def counts(rows: pd.DataFrame) -> dict[str, int]:
    return rows.drop_duplicates("race_id")["種類"].value_counts().to_dict()


def line(title: list[object], rows: pd.DataFrame, races: pd.DataFrame, book: money.Book, bets: pd.DataFrame | None = None) -> list[object]:
    """成績の表の1行。``title`` は方式と分前、``rows`` は台帳の行。母数は ``rows`` にあるレース。精算できる買い目が1つも無ければ、数だけ出す。"""
    bets, kinds = bets_of(rows) if bets is None else bets, counts(rows)
    mine = races[races["race_id"].isin(set(rows["race_id"]))]
    finished = set(book.payouts["race_id"])
    waiting = int((~mine["race_id"].isin(finished) & (mine["stage"] != report.CANCELLED)).sum())
    front = [*title, rows["開催日"].min() if len(rows) else "－", len(mine), waiting]
    middle = [kinds.get(decision.SKIP, 0), kinds.get(FAILED, 0), kinds.get(decision.FALLBACK, 0)]
    if bets.empty or not bets["race_id"].isin(finished).any():
        return [*front, 0, common.pct(0.0), *middle, *NOTHING]
    v = report.evaluate(str(title[0]), mine, bets, book, set(rows.loc[rows["種類"] == FAILED, "race_id"])).values
    return [*front, f"{v['購入レース']:.0f}", common.pct(v["購入率"]), *middle, f"{v['平均点数']:.1f}", common.pct(v["レースの的中率"]), common.pct(v["回収率"]),
            f"{common.pct(v['95%の幅の下'], 0)}〜{common.pct(v['95%の幅の上'], 0)}", common.pct(v["払戻の上位5件を除いた回収率"]), f"{v['購入額']:,.0f}", f"{v['払戻額']:,.0f}", f"{v['純利益']:+,.0f}"]


def order(key: tuple[str, int]) -> tuple[int, str, int]:
    """決めた方式・本番の通知・今の方式・候補の順。同じ方式は、買う時刻の主なもの（14 分前）から。"""
    method, minutes = key
    rank = {places.MAIN_METHOD: 0, arrived.METHOD: 1, live_notice.NAME: 2, places.CURRENT_METHOD: 3}.get(method, 4)
    return rank, method, -minutes


def target_rows(part: pd.DataFrame, races: pd.DataFrame, book: money.Book) -> list[list[object]]:
    """1つの対象の、方式ごとの行。決めた方式とレースが違う方式には、決めた方式を同じレースだけで数えた行を添える。"""
    groups = {key: rows for key, rows in part.groupby(["方式", "分前"], sort=False)}
    out = []
    for method, minutes in sorted(groups, key=order):
        rows = groups[method, minutes]
        out.append(line([method, minutes], rows, races, book))
        main = groups.get((places.MAIN_METHOD, arrived.MODEL_OF.get(minutes, minutes)), groups.get((places.MAIN_METHOD, base.MAIN_MINUTES)))
        if method == places.MAIN_METHOD or main is None or set(main["race_id"]) == set(rows["race_id"]):
            continue
        same = main[main["race_id"].isin(set(rows["race_id"]))]
        out.append(line([SAME_RACES, int(same["分前"].iloc[0]) if len(same) else minutes], same, races, book))
    return out


def groups_of(rows: pd.DataFrame, target: str, book: money.Book) -> list[list[object]]:
    """推奨度ごと・通常と代替ごとの、買ったレースの成績。"""
    bets, out = bets_of(rows), []
    done = money.settle(bets[bets["race_id"].isin(set(book.payouts["race_id"]))], book) if len(bets) else bets
    for column in ("confidence", "kind"):
        for name, part in done.groupby(column) if len(done) else []:
            race = part.groupby("race_id")["paid"].sum()
            out.append([target, name, len(race), common.pct((race > 0).mean()), common.pct(part["paid"].sum() / part["stake"].sum()) if part["stake"].sum() else "－"])
    return out


def totals(rows: pd.DataFrame, races: pd.DataFrame, book: money.Book, minutes: int) -> list[list[object]]:
    """決めた方式の、4対象の合計（決めた金額・1点100円・1レース同額）。"""
    bets = bets_of(rows)
    if bets.empty:
        return [line(["4対象合計", minutes], rows, races, book)]
    same = bets.assign(stake=bets["stake"] * RACE_YEN / bets.groupby("race_id")["stake"].transform("sum"))
    ways = {"決めた金額": bets, "1点100円": bets.assign(stake=100), f"1レース{RACE_YEN:,}円": same}
    return [line([f"4対象合計・{name}", minutes], rows, races, book, part) for name, part in ways.items()]


def race_summaries(rows: pd.DataFrame) -> dict[str, str]:
    """レース → 買い目の1行の形（種類と、買い目の並び）。"""
    return {race: summary(part["種類"].iloc[0], part[["券種", "a", "b", "c", "金額"]].itertuples(index=False, name=None)) for race, part in rows.groupby("race_id")}


def spread(values: pd.Series) -> str:
    """まん中と9割点。"""
    values = pd.to_numeric(values, errors="coerce").dropna()
    return f"{values.median():.0f}・{values.quantile(0.9):.0f}" if len(values) else "－"


def arrived_pairs(table: pd.DataFrame, target: str) -> list[tuple[int, int, pd.DataFrame, pd.DataFrame]]:
    """（形の分, 買う時刻の分, 決めた方式の行, 届いた分の版の行）。両方に書いてあるレースだけ。"""
    out = []
    for buy, model in arrived.MODEL_OF.items():
        usual = table[(table["方式"] == places.MAIN_METHOD) & (table["対象"] == target) & (table["分前"] == model)]
        real = table[(table["方式"] == arrived.METHOD) & (table["対象"] == target) & (table["分前"] == buy)]
        both = set(usual["race_id"]) & set(real["race_id"])
        if both:
            out.append((model, buy, usual[usual["race_id"].isin(both)], real[real["race_id"].isin(both)]))
    return out


def arrived_counts(table: pd.DataFrame, sheet: pd.DataFrame) -> list[list[object]]:
    """決めた方式と、届いた分の版の、買い目の同じ・違うと、使った断面の古さ。"""
    out = []
    for target in base.TARGETS:
        for model, buy, usual, real in arrived_pairs(table, target):
            a, b = race_summaries(usual), race_summaries(real)
            lost = set(real.loc[(real["種類"] == FAILED) & real["理由"].str.startswith(arrived.LOST), "race_id"])
            same = sum(a[race] == b[race] for race in a if race not in lost)
            seen = sheet[sheet["race_id"].isin(set(a)) & (sheet["分前"] == buy)]
            out.append([target, f"{model}分前までの発表 → {buy}分前に届いていた分", len(a), same, len(a) - same - len(lost), len(lost), int((seen["決めた方式と同じ発表か"] == "同じ").sum()),
                        int((seen["買う時刻より何分前か"] > base.STALE_MINUTES).sum()), spread(seen["決めた方式の断面は発走の何分前か"]), spread(seen["発走の何分前の発表か"])])
    return out


def arrived_results(table: pd.DataFrame, races: pd.DataFrame, book: money.Book) -> list[list[object]]:
    """同じレースでの、決めた方式と、届いた分の版の成績。"""
    out = []
    for target in base.TARGETS:
        for model, buy, usual, real in arrived_pairs(table, target):
            out += [line([f"{target}・{places.MAIN_METHOD}", model], usual, races, book), line([f"{target}・{arrived.METHOD}", buy], real, races, book)]
    return out


def arrived_text(table: pd.DataFrame, races: pd.DataFrame, book: money.Book, sheet: pd.DataFrame) -> list[str]:
    counts = arrived_counts(table, sheet)
    if not counts:
        return []
    return ["## 買う時刻に届いていたオッズで決めた版（届いた分）との比べ", "",
            "- 決めた方式の 14・12 分前は「その時刻までに発表された分」で決める。届いた分の版は、発走 10・8 分前に、実際に手元に届いていた、いちばん新しい発表で決める（形と線は同じ）。",
            "- 「届いた発表が古い」は、届いていた発表が、買う時刻より 20 分を超えて前だったレース。どの発表が届いていたかは 届いた発表.csv。", "",
            common.table(ARRIVED_HEAD, counts), "", "同じレースの成績:", "", common.table(HEAD, arrived_results(table, races, book)), ""]


def failures(rows: pd.DataFrame) -> list[str]:
    part = rows[(rows["種類"] == FAILED) & (rows["方式"] == places.MAIN_METHOD)].drop_duplicates(["分前", "race_id"])
    return [f"- {row.対象}・{row.分前}分前・{row.race_id}: {row.理由}" for row in part.itertuples()] or ["- なし"]


def read_json(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def gap_text(gaps: pd.DataFrame) -> str:
    """食い違ったレースの数（方式・買う時刻ごとに数える）と、対象ごとの内訳。"""
    found = gaps.drop_duplicates(["方式", "対象", "分前", "race_id"])
    inside = "・".join(f"{target} {count}" for target, count in found.groupby("対象", sort=False).size().items())
    return f"{len(found)}" + (f"（{inside}）" if inside else "")


def notes(gaps: pd.DataFrame, unsold: int = 0) -> list[str]:
    """成績の表の前に出す、記録の様子（結果待ちの日・研究の買い目との照合・食い違い・発売の無い買い目・候補の失敗）。"""
    waiting, different, failed = read_json(places.PENDING, []), read_json(p09_compare.FOUND, None), read_json(live_candidates.FAILURES, {})
    count = "まだ比べていない" if different is None else f"違いのあるレース {sum(len(found[name]) for found in different.values() for name in p09_compare.DIFFERENT)}"
    out = [f"- 結果待ちの日（結果が入ったあとの回で台帳に入る）: {'、'.join(waiting) or 'なし'}", f"- 研究で保存した買い目との照合（記録の初日より前の期間）: {count}（研究の買い目との照合.md）",
           f"- あとの計算が台帳と違ったレース（食い違い.csv。台帳は変えていない）: {gap_text(gaps)}", f"- 発売の無い券種の買い目（数えていない）: {unsold} 点"]
    lost = [f"{target}・{name}（{reason}）" for target, some in failed.items() for name, reason in some.items()]
    return [*out, f"- 記録できなかった候補: {'、'.join(lost) or 'なし'}", f"- 届いた分の版で、判断を作れなかった組（次の回がやり直す）: {'、'.join(read_json(arrived.FAILURES, [])) or 'なし'}"]


def text(table: pd.DataFrame, races: pd.DataFrame, book: money.Book, end: str, extra: tuple[str, ...] = (), sheet: pd.DataFrame | None = None) -> str:
    head = [f"# 並行記録の成績（{places.START}〜{end} の前日）", "", "- 本番の通知・購入とは別に、買い目を記録だけしたもの。馬券は買っていない。",
            "- 決めた方式と候補の買い目は、買う時刻までに発表されたオッズと、前の日までの成績だけで作る。ただし、計算したのは開催のあと（台帳の「記録した時刻」）。",
            f"- {live_notice.NAME}は、{live_notice.START} から、発走の 10 分ほど前に決めた方式で作って、実際に通知した買い目。通知の記録の無いレースは「作れない」に数える。",
            f"- {places.CURRENT_METHOD}は、これまでの予想の買い目（1点 100 円として数える）。{live_notice.START} より前は実際に通知した買い目、それからあとは通知に出さずに記録だけしたもの。記録の無いレースは「作れない」に数える。",
            "- 日数の少ないうちは、回収率の良し悪しを言えない（1〜3年の単位で見る）。", *extra, ""]
    if table.empty:
        return "\n".join([*head, "台帳に、まだレースがありません。", ""])
    by_target, detail, whole = [], [], []
    for target in base.TARGETS:
        part = table[table["対象"] == target]
        by_target += [f"### {target}", "", common.table(HEAD, target_rows(part, races, book)) if len(part) else EMPTY, ""]
    main = table[table["方式"] == places.MAIN_METHOD]
    for minutes, rows in sorted(main.groupby("分前"), key=lambda item: -item[0]):
        whole += totals(rows, races, book, minutes)
        detail += [f"### {minutes}分前", "", common.table(SMALL, [cell for target in base.TARGETS for cell in groups_of(rows[rows["対象"] == target], target, book)]), ""]
    for method in (arrived.METHOD, live_notice.NAME, places.CURRENT_METHOD):
        whole += [line([f"{method}・4対象合計", int(minutes)], rows, races, book) for minutes, rows in sorted(table[table["方式"] == method].groupby("分前"), key=lambda item: -item[0])]
    compared = arrived_text(table, races, book, sheet) if sheet is not None else []
    return "\n".join([*head, "## 対象ごと（決めた方式・今の方式・候補を、同じレースで）", "", *by_target, "## 4対象の合計", "", common.table(HEAD, whole), "", *compared,
                      "## 決めた方式の、推奨度ごと・通常と代替ごと", "", *detail, "## 決めた方式が買い目を作れなかったレース", "", *failures(table), ""])


def main() -> None:
    end = places.must_be_parallel()
    common.lower_priority()
    book = Ledger(places.OUT, "", pd.Timestamp.now())
    table = book.read()
    races = pd.read_parquet(base.DATA / "races.parquet")
    races = races[(races["date"] >= places.START) & (races["date"] < end)]
    paid = money.Book.read()
    table, unsold = sellable(table[table["race_id"].isin(set(races["race_id"]))], paid)
    (places.OUT / "成績.md").write_text(text(table, races, paid, end, tuple(notes(book.gaps(), unsold)), arrived.read_sheet()), encoding="utf-8", newline="\n")
    print(f"書きました: {places.OUT / '成績.md'}（台帳のレース {table['race_id'].nunique()}）", flush=True)


if __name__ == "__main__":
    main()
