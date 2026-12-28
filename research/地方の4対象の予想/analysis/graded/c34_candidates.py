"""並行記録に載せる案（candidates_live.py）を、並行記録と同じ道すじで過去の3つの期間に当て、決めた方式と同じレースで比べる。

    python c34_candidates.py

どの期間も、もう見た期間（使っていないデータでの結果ではない）。広げた分（格の無い交流重賞）は混ぜずに、全レースで買い目が出ることだけを確かめる。
出力は graded/32-並行記録に載せる案の成績.md と data/candidates-<時刻>.parquet。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import c21_widened as widened
import candidates_live
import g_cards
import g_common as g
from c22_boards import opened
from g_common import base, common

import decision
import money
import odds
import report

NOW, PERIODS, MOMENTS = "決めた方式（複勝1点）", ("作る", "選ぶ", "最後"), ("14", "12")
WHOLE = "3つの期間の合計"
ROUNDS = 4000


def made_bets(moment: str) -> dict[str, pd.DataFrame]:
    """方式 → 買い目の表。決めた方式は、保存してある買い目をそのまま読む。"""
    kept = pd.concat([pd.read_parquet(base.REPORTS / "data" / f"bets-{base.GRADED}-{period}-K{moment}.parquet") for period in PERIODS], ignore_index=True)
    found = {NOW: [kept]} | {name: [] for name in candidates_live.CANDIDATES}
    for periods in (("作る", "選ぶ"), ("最後",)):
        cards, _ = g_cards.cards(moment, periods)
        for name, function in candidates_live.CANDIDATES.items():
            made, missing = function(int(moment), cards, periods)
            found[name].append(decision.bet_table(made))
            print(moment, name, periods, len(made), "レース・作れない", len(missing), flush=True)
    return {name: pd.concat(parts, ignore_index=True) for name, parts in found.items()}


def results(bets: dict[str, pd.DataFrame], races: dict[str, pd.DataFrame], book: money.Book) -> dict[tuple[str, str], report.Result]:
    return {(name, period): report.evaluate(name, part, table[table["race_id"].isin(set(part["race_id"]))], book) for name, table in bets.items() for period, part in races.items()}


def cell(result: report.Result) -> str:
    v = result.values
    return f"{common.pct(v['レースの的中率'], 0)}・{common.pct(v['回収率'])}（{v['95%の幅の下'] * 100:.0f}〜{v['95%の幅の上'] * 100:.0f}・除き{v['払戻の上位5件を除いた回収率'] * 100:.0f}）"


def per_race(result: report.Result) -> pd.DataFrame:
    return result.settled.groupby("race_id")[["stake", "paid"]].sum()


def gap(mine: report.Result, now: report.Result) -> str:
    """同じレースでの回収率の差（案 − 決めた方式）と、レース単位の再抽出で出した 95% の幅。"""
    both = per_race(mine).join(per_race(now), lsuffix="_a", rsuffix="_b", how="outer").fillna(0.0).to_numpy()
    pick = np.random.default_rng(g.SEED).integers(0, len(both), (ROUNDS, len(both)))
    total = both[pick].sum(axis=1)
    spread = np.quantile(total[:, 1] / total[:, 0] - total[:, 3] / total[:, 2], [0.025, 0.975]) * 100
    whole = both.sum(axis=0)
    return f"{(whole[1] / whole[0] - whole[3] / whole[2]) * 100:+.1f}（{spread[0]:+.0f}〜{spread[1]:+.0f}）"


def different(mine: pd.DataFrame, now: pd.DataFrame, races: set[str]) -> int:
    """買い目が1点でも違うレースの数。"""
    keys = ["ticket", "a", "b", "c"]
    sets = [table[table["race_id"].isin(races)].groupby("race_id")[keys].apply(lambda part: frozenset(part.itertuples(index=False, name=None))) for table in (mine, now)]
    both = pd.concat(sets, axis=1, keys=("a", "b"))
    return int((both["a"] != both["b"]).sum())


def year_rows(found: dict[tuple[str, str], report.Result]) -> list[list[object]]:
    tables = {name: found[(name, WHOLE)].slices["年"] for name in dict.fromkeys(name for name, _ in found)}
    years = sorted(set().union(*[set(table.index) for table in tables.values()]))
    return [[year, *[f"{int(table.loc[year, 'レース'])}・{common.pct(table.loc[year, '回収率'], 0)}" if year in table.index else "－" for table in tables.values()]] for year in years]


def wide_rows() -> list[list[object]]:
    """広げた分で、どの案も買い目を出せたか（置き場をこの中だけ移す）。"""
    shared = base.DATA, g.DATA
    widened.move_to_wide()
    rows, book = [], money.Book.read()
    for moment in MOMENTS:
        for name, function in candidates_live.CANDIDATES.items():
            kinds, stake, paid, hit, held, failed = [], 0.0, 0.0, 0, 0, 0
            for period in PERIODS:
                cards, _ = g_cards.cards(moment, (period,))
                made, missing = function(int(moment), cards, (period,))
                races = odds.races(base.GRADED, period)
                one = report.evaluate(name, races, decision.bet_table(made), book).values
                kinds += [part.kind for part in made]
                stake, paid, hit, held, failed = stake + one["購入額"], paid + one["払戻額"], hit + int(one["的中レース"]), held + int(one["買い目を出したレース"]), failed + len(missing)
            rows.append([f"{moment}分前", name, held, failed, kinds.count(decision.NORMAL), kinds.count(decision.FALLBACK), hit, common.pct(paid / stake)])
    base.DATA, g.DATA = shared
    return rows


def main() -> None:
    common.lower_priority()
    opened.confirm(base.GRADED)
    book = money.Book.read()
    races = {period: odds.races(base.GRADED, period) for period in PERIODS}
    races[WHOLE] = pd.concat(races.values(), ignore_index=True)
    lines = ["# 並行記録に載せる案の成績", "", "- 並行記録が呼ぶのと同じ関数（graded/candidates_live.py）を、過去のレースに当てたもの。1点 100 円。どの期間も、もう見た期間で、使っていないデータでの結果ではない。",
             "- 欄は 的中率・回収率（95% の幅・払戻の上位5件を除いた回収率）。使えるオッズが無いレースなどは、決めた方式の買い目（代替）で数えている。", ""]
    details = []
    for moment in MOMENTS:
        bets = made_bets(moment)
        found = results(bets, races, book)
        pd.concat([table.assign(method=name) for name, table in bets.items()], ignore_index=True).to_parquet(g.DATA / f"candidates-{moment}.parquet", index=False)
        held = {period: set(part["race_id"]) & set(book.payouts["race_id"]) for period, part in races.items()}
        fallback = {name: table[table["race_id"].isin(held[WHOLE]) & (table["kind"] == decision.FALLBACK)]["race_id"].nunique() for name, table in bets.items()}
        lines += [f"## 発走 {moment} 分前", "", common.table(["方式", "点数", *PERIODS, WHOLE, "代替のレース"], [[name, f"{found[(name, WHOLE)].values['平均点数']:.1f}", *[cell(found[(name, period)]) for period in (*PERIODS, WHOLE)], fallback[name]] for name in bets]), "",
                  "決めた方式との、同じレースでの回収率の差（ポイント。かっこは 95% の幅）:", "", common.table(["案", *PERIODS, WHOLE, "買い目が違うレース"], [[name, *[gap(found[(name, period)], found[(NOW, period)]) for period in (*PERIODS, WHOLE)], f"{different(bets[name], bets[NOW], held[WHOLE])} / {len(held[WHOLE])}"] for name in bets if name != NOW]), "",
                  f"年ごと（レース数・回収率）:", "", common.table(["年", *bets], year_rows(found)), ""]
        details += [f"## 発走 {moment} 分前の全部の項目（{WHOLE}）", "", report.markdown([found[(name, WHOLE)] for name in bets], detail=False), ""]
        details += [f"## 発走 {moment} 分前の全部の項目（{period}）\n\n{report.markdown([found[(name, period)] for name in bets], detail=False)}\n" for period in PERIODS] if moment == "14" else []
    lines += ["## 広げた分（格の無い交流重賞）で買い目が出るか", "", "- もとの交流重賞とは混ぜない。数が少ないので、回収率は良し悪しの根拠にならない。", "", common.table(["時刻", "案", "買い目を出したレース", "作れない", "通常", "代替", "的中", "回収率"], wide_rows()), ""]
    g.write(g.OUT / "32-並行記録に載せる案の成績.md", [*lines, *details])
    print("\n".join(lines))


if __name__ == "__main__":
    main()
