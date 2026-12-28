"""1レースの予算（500・1,000・2,000・3,000円）と点数の上限の比べ。買うレースと組は同じで、金額の割り振りと点数だけが変わる。 n23_budget.py

出力: reports/地方の4対象の予想/banei/09-予算と点数.csv
"""

from __future__ import annotations

from dataclasses import replace

import pandas as pd

import runs
import backtest
import common
import money
import strategy

ITEMS = ("購入率", "平均点数", "レースの的中率", "購入額", "払戻額", "純利益", "回収率", "95%の幅の下", "95%の幅の上", "払戻の上位5件を除いた回収率", "最大の落ち込み", "最大連敗")


def main() -> None:
    common.lower_priority()
    table, horses, book, rows = pd.read_parquet(runs.DATA / "cand-main-mix.parquet"), pd.read_parquet(runs.DATA / "main-mix-horses.parquet"), money.Book.read(), []
    plan = strategy.PLAN
    forms = {"1点100円": (plan, None), **{f"予算 {budget:,}円": (plan, budget) for budget in (500, 1000, 2000, 3000)}}
    for most in (1, 2, 3):
        forms[f"券種ごとに多くて {most} 点・1点100円"] = (replace(plan, tickets={ticket: (floor, line, min(most, limit)) for ticket, (floor, line, limit) in plan.tickets.items()}), None)
    for label, (some, budget) in forms.items():
        for period in ("作る", "選ぶ"):
            made, missing = backtest.decisions(period, horses, table, book, some, budget)
            result = backtest.evaluate(label, period, made, missing, book)
            rows.append({"形": label, "期間": period, **{name: round(float(result.values.get(name, float("nan"))), 4) for name in ITEMS}})
            print(period, backtest.report.line(result), flush=True)
    pd.DataFrame(rows).to_csv(runs.FOLDER / "09-予算と点数.csv", index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
