"""strategy.decide を全レースに当て、検査・精算・報告まで通す。

    python c13_backtest.py          # 作る・選ぶの、14 分前（主）・12 分前・確定（参考）

出力は graded/09-選んだ形の成績.md・10-印と推奨度.md・data/decisions-<時刻>.parquet。最後の評価は evaluate_final.py が、同じ run を期間「最後」で呼ぶ。
"""

from __future__ import annotations

from dataclasses import replace

import pandas as pd

import g_common as g
import g_cards
import g_export
import strategy
from g_card import runners
from g_common import base, common

import decision
import money
import odds
import report


def run(moment: str, periods: tuple[str, ...], drop_odds: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """(買い目の表・印の表・断面の様子の表・買い目を作れなかったレースの理由)。検査に通らない判断が1つでもあれば止める。買い目を作れないレース（中止・欠け）は、理由を書いて買い目の表に入れない（母数には残る）。``drop_odds`` は、オッズが届かなかったものとして代替の形を全レースで試す。"""
    cards, states = g_cards.cards(moment, periods)
    decisions, marks, heads, missing = [], [], [], {}
    for race, card in cards.items():
        used = replace(card, has_odds=False) if drop_odds else card
        try:
            made = strategy.decide(used)
        except strategy.NoTicket as reason:
            missing[race] = str(reason)
            continue
        wrong = decision.problems(made, g_cards.frames(used), card.sold)
        if wrong:
            raise ValueError(f"{race}: {wrong}")
        decisions.append(made)
        table = runners(used)[0].set_index("horse_no")
        heads.append((race, table.loc[made.bets[0][1], "pop"], table.loc[made.bets[0][1], "price"]))
        marks += [(race, number, mark, table.loc[number, "pop"], table.loc[number, "win"]) for number, mark in made.marks.items()]
    bets = decision.bet_table(decisions).merge(pd.DataFrame(heads, columns=["race_id", "rank", "odds"]), on="race_id")
    return bets, pd.DataFrame(marks, columns=["race_id", "horse_no", "mark", "pop", "win"]), states, missing


def evaluate(title: str, period: str, bets: pd.DataFrame, book: money.Book) -> report.Result:
    """期間の全レースを母数にする（中止・欠けも渡す。断面の無いレースは代替の買い目で数える）。"""
    races = odds.races(base.GRADED, period)
    return report.evaluate(title, races, bets[bets["race_id"].isin(set(races["race_id"]))], book)


def mark_table(marks: pd.DataFrame, races: set[str], book: money.Book, entries: pd.DataFrame) -> list[list[object]]:
    """印ごとの 頭数・勝率・連対率・3着以内率・単勝と複勝の回収率・平均人気・平均オッズ。"""
    part = marks[marks["race_id"].isin(races & set(book.payouts["race_id"]))].merge(entries[["race_id", "horse_no", "finish"]], on=["race_id", "horse_no"], how="left")
    rows = []
    for mark in decision.MARKS:
        some = part[part["mark"] == mark]
        if some.empty:
            continue
        rates = []
        for ticket in ("単勝", "複勝"):
            sold = set(book.sold[(book.sold["ticket"] == ticket) & (book.sold["sold"] == 1)]["race_id"])
            done = money.settle(some[some["race_id"].isin(sold)].assign(ticket=ticket, a=lambda d: d["horse_no"], b=0, c=0, stake=100)[["race_id", "ticket", "a", "b", "c", "stake"]], book)
            rates.append(common.pct(done["paid"].sum() / max(done["stake"].sum(), 1)))
        ranks = some["finish"].where(some["finish"] > 0)
        rows.append([mark, len(some), *[common.pct((ranks <= line).mean()) for line in (1, 2, 3)], *rates, f"{some['pop'].mean():.1f}", f"{some['win'].mean():.1f}"])
    return rows


def grade_table(result: report.Result) -> list[list[object]]:
    rows = []
    for name, part in result.settled.groupby("confidence"):
        low, high = g.boot_rate(part["paid"].to_numpy(), part["stake"].to_numpy())
        rows.append([result.title, name, len(part), common.pct((part["paid"] > 0).mean()), common.pct(part["paid"].sum() / max(part["stake"].sum(), 1)), f"{low * 100:.0f}〜{high * 100:.0f}"])
    return rows


def main() -> None:
    common.lower_priority()
    book = money.Book.read()
    entries = pd.concat([odds.entries(base.GRADED, period) for period in ("作る", "選ぶ")])
    results, marks_out = {}, ["# 印と推奨度の成績", ""]
    grades = []
    for moment in ("14", "12", "確定"):
        bets, marks, states, missing = run(moment, ("作る", "選ぶ"))
        bets.to_parquet(g.DATA / f"decisions-{moment}.parquet", index=False)
        name = moment if moment == "確定" else f"K{moment}"
        print(name, states.groupby(["period", "state"]).size().to_dict(), "代替", int((bets["kind"] == decision.FALLBACK).sum()), "買い目を作れない", missing)
        for period in ("作る", "選ぶ"):
            if moment != "確定":
                g_export.save(period, moment, bets, missing)
            results[(moment, period)] = evaluate(f"{period}・{name}", period, bets, book)
            print(report.line(results[(moment, period)]))
            grades += grade_table(results[(moment, period)])
            races = set(odds.races(base.GRADED, period)["race_id"])
            marks_out += [f"## {period}・{name}", "", common.table(["印", "頭数", "勝率", "連対率", "3着以内率", "単勝の回収率", "複勝の回収率", "平均人気", "平均オッズ"], mark_table(marks, races, book, entries)), ""]
    blind, *_ = run("確定", ("作る", "選ぶ"), drop_odds=True)
    backup = [evaluate(f"代替2だけ・{period}", period, blind, book) for period in ("作る", "選ぶ")]
    for result in backup:
        print(report.line(result))
    marks_out += ["## 推奨度ごと", "", common.table(["期間・時刻", "推奨度", "レース", "的中率", "回収率", "幅"], grades), ""]
    g.write(g.OUT / "10-印と推奨度.md", marks_out)
    g.write(g.OUT / "09-選んだ形の成績.md", ["# 選んだ形の成績（全レースで買う・複勝 1 点 100 円）", "", "- どの列も期間の全レースが母数。断面が無い・20 分より古いレースは、代替の買い目で数えている。確定は参考。", "", report.markdown([results[key] for key in results] + backup, detail=False), "",
                                      "## 選ぶ・K14 の内訳", "", report.markdown([results[("14", "選ぶ")]]), "", "## 作る・K14 の内訳", "", report.markdown([results[("14", "作る")]])])
    print("\n".join(marks_out))


if __name__ == "__main__":
    main()
