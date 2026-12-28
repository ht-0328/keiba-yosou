"""予算（500・1,000・2,000・3,000 円）と、買う時刻の比べ。

    python c14_budget.py

- 予算の割り方は 2 つだけ: 「複勝だけ」（選んだ形。予算を全部 1 点に入れる）と「当たりを広げる」（複勝に 6 割、残りを 3 連複の確率上位 3 点に等分。100 円単位）。
- 時刻は、14・12 分前（主）と、買えない時刻の参考として 5 分前・確定。同じレースで比べるため、14 分前の断面があるレースだけを数える。
出力は graded/11-予算と時刻.md。
"""

from __future__ import annotations

import pandas as pd

import c13_backtest as backtest
import g_common as g
from c09_catalog import settled_board, top
from g_common import base, common

import money

BUDGETS = (500, 1000, 2000, 3000)
MOMENTS = (("60", "60分前"), ("30", "30分前"), ("18", "18分前"), ("14", "14分前（主）"), ("12", "12分前"), ("10", "10分前（参考）"), ("5", "5分前（買えない時刻・参考）"))


def spread(bets: pd.DataFrame, trio: pd.DataFrame, budget: int) -> pd.DataFrame:
    each = int(budget * 0.4 / 3 // 100 * 100)
    place = bets.assign(stake=budget - each * 3)
    return pd.concat([place, trio.assign(stake=each)])[["race_id", "ticket", "a", "b", "c", "stake"]] if each else place


def row(name: str, bets: pd.DataFrame, book: money.Book) -> list[object]:
    done = money.settle(bets[["race_id", "ticket", "a", "b", "c", "stake"]], book)
    races = done.groupby("race_id")[["paid", "stake"]].sum()
    low, high = g.boot_rate(races["paid"].to_numpy(), races["stake"].to_numpy())
    line = (races["paid"] - races["stake"]).cumsum()
    drop = float((line.cummax().clip(lower=0) - line).max())
    return [name, len(races), f"{len(done) / len(races):.1f}", common.pct((races["paid"] > 0).mean()), common.pct(races["paid"].sum() / races["stake"].sum()), f"{low * 100:.0f}〜{high * 100:.0f}", f"{races['paid'].sum() - races['stake'].sum():+,.0f}", f"{drop:,.0f}"]


def main() -> None:
    common.lower_priority()
    book = money.Book.read()
    done = settled_board("14")
    trio = top(done[done["ticket"] == "3連複"], "pm", 3)[["race_id", "ticket", "a", "b", "c"]]
    head = ["", "レース", "点数", "的中率", "回収率", "幅", "損益（円）", "最大の落ち込み（円）"]
    lines = ["# 予算と時刻の比べ", ""]
    bets, _, states, _ = backtest.run("14", ("作る", "選ぶ"))
    for period in ("作る", "選ぶ"):
        ids = set(states.loc[(states["period"] == period) & (states["state"] == "あり"), "race_id"]) & set(done["race_id"]) & set(book.payouts["race_id"])
        some, three = bets[bets["race_id"].isin(ids)], trio[trio["race_id"].isin(ids)]
        rows = [row(f"{budget:,} 円・{name}", made, book) for budget in BUDGETS for name, made in (("複勝だけ", some.assign(stake=budget)), ("当たりを広げる", spread(some, three, budget)))]
        lines += [f"## 予算: {period}・14分前", "", common.table(head, rows), ""]
    timed = {name: backtest.run(moment, ("作る", "選ぶ")) for moment, name in MOMENTS}
    for period in ("作る", "選ぶ"):
        common_ids = set.intersection(*[set(states.loc[(states["period"] == period) & (states["state"] == "あり"), "race_id"]) for _, _, states, _ in timed.values()]) & set(book.payouts["race_id"])
        lines += [f"## 時刻: {period}（全部の時刻に断面があるレース）", "", common.table(head, [row(name, made[made["race_id"].isin(common_ids)], book) for name, (made, *_) in timed.items()]), ""]
    g.write(g.OUT / "11-予算と時刻.md", lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
