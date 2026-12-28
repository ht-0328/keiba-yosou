"""選んだ形が、種・線・買う時刻・使う形を変えても保つかを数える。 n17_robust.py <種 | 時刻 | 線>

- 種: 1段目の種を1つだけ・2つずつにして、2段目から作り直す。
- 時刻: 14（主）・12・10・8・20・30 分前と、オッズを使わない形。
- 線: 期待値の線と確率の下限を少し動かす（主の形の表を使う）。
出力: reports/地方の4対象の予想/banei/06-崩れの確かめ-<種類>.csv
"""

from __future__ import annotations

import sys
from dataclasses import replace

import pandas as pd

import runs
import backtest
import common
import money
import pipeline
import report
import strategy
from evaluate_final import FORM, MINUTES, SEEDS

ITEMS = ("購入率", "平均点数", "レースの的中率", "回収率", "95%の幅の下", "95%の幅の上", "払戻の上位5件を除いた回収率", "黒字の月の割合")


def row(label: str, horses: pd.DataFrame, table: pd.DataFrame, book: money.Book, plan: strategy.Plan = strategy.PLAN) -> list[dict]:
    out = []
    for period in ("作る", "選ぶ"):
        made, missing = backtest.decisions(period, horses, table, book, plan)
        result = backtest.evaluate(label, period, made, missing, book)
        out.append({"形": label, "期間": period, **{name: round(result.values.get(name, float("nan")), 4) for name in ITEMS}})
        print(period, report.line(result), flush=True)
    return out


def main() -> None:
    common.lower_priority()
    kind, book, rows = sys.argv[1], money.Book.read(), []
    if kind == "種":
        for seeds in [[seed] for seed in SEEDS] + [SEEDS[:2], SEEDS[2:]]:
            rows += row(f"種 {seeds}", *pipeline.tables("作る＋選ぶ", MINUTES, seeds)[FORM], book)
    elif kind == "時刻":
        for minutes in [int(name) for name in sys.argv[2:]] or (12, 10, 8, 20, 30):
            for form, tables in pipeline.tables("作る＋選ぶ", minutes, SEEDS).items():
                rows += row(f"{minutes} 分前・{form}", *tables, book)
    else:
        horses, table = pipeline.tables("作る＋選ぶ", MINUTES, SEEDS)[FORM]
        plan = strategy.PLAN
        for shift in (-0.10, -0.05, 0.0, 0.05, 0.10):
            rows += row(f"期待値の線 {shift:+.2f}", horses, table, book, replace(plan, tickets={ticket: (floor, line + shift, most) for ticket, (floor, line, most) in plan.tickets.items()}))
        for scale in (0.7, 1.3):
            rows += row(f"確率の下限 ×{scale}", horses, table, book, replace(plan, tickets={ticket: (floor * scale, line, most) for ticket, (floor, line, most) in plan.tickets.items()}))
        for value in (0.0, 0.5, 0.7):
            rows += row(f"消の線 {value}", horses, table, book, replace(plan, danger_value=value))
        rows += row(f"1券種だけ {not plan.one_kind}", horses, table, book, replace(plan, one_kind=not plan.one_kind))
    path = runs.FOLDER / f"06-崩れの確かめ-{kind}.csv"
    table = pd.DataFrame(rows)
    if path.exists() and kind == "時刻":
        table = pd.concat([pd.read_csv(path), table]).drop_duplicates(["形", "期間"], keep="last")
    table.to_csv(path, index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
