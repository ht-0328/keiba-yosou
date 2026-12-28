"""券種の組と購入率の線を、印・消の縛りを通した判断（strategy.decide）で比べる。形はここの「作る」で決めた。 n21_plans.py

線は、券種ごとに「作る」でその券種だけを買った購入率が 10・15・20% になる値（n20_switch.py と同じ）。
出力: 試した方式.csv に足す・画面。
"""

from __future__ import annotations

from dataclasses import replace

import pandas as pd

import runs
import backtest
import common
import money
import strategy
import trial
from n11_portfolio import FLOOR
from n20_switch import MOST, lined

SETS = {"単＋馬連＋3複": ("単勝", "馬連", "3連複"), "単＋馬連＋ワ＋3複": ("単勝", "馬連", "ワイド", "3連複"), "単＋ワ＋3複": ("単勝", "ワイド", "3連複"), "馬連＋ワ＋3複": ("馬連", "ワイド", "3連複"), "3複": ("3連複",)}


def plan_of(kinds: tuple[str, ...], lines: dict[str, float], **other) -> strategy.Plan:
    return replace(strategy.PLAN, tickets={ticket: (FLOOR[ticket], round(lines[ticket], 2), MOST[ticket]) for ticket in kinds}, one_kind=False, **other)


def scored(made: list, book: money.Book, table: pd.DataFrame) -> pd.DataFrame:
    """判断の一覧を、試した方式の物差し（trial.record）に渡せる買い目の表にする。"""
    bets = backtest.decision.bet_table(made)
    done = money.settle(bets, book)
    done["back"] = (done["paid"] / done["stake"]).where(~done["refunded"])
    return done.merge(table[["race_id", "ticket", "a", "b", "c", "p", "ev", "date"]], on=["race_id", "ticket", "a", "b", "c"], how="left")


def main() -> None:
    common.lower_priority()
    table, horses, book = pd.read_parquet(runs.DATA / "cand-main-mix.parquet"), pd.read_parquet(runs.DATA / "main-mix-horses.parquet"), money.Book.read()
    for rate in (0.10, 0.15, 0.20):
        _, lines = lined(table, rate)
        for label, kinds in SETS.items():
            for note, other in (("消あり", {}), ("消なし", {"danger_value": 0.0})):
                plan = plan_of(kinds, lines, **other)
                made = [one for period in ("作る", "選ぶ") for one in backtest.decisions(period, horses, table, book, plan)[0]]
                trial.record(f"判断 {label} 線{rate:.0%} {note}", scored(made, book, table))


if __name__ == "__main__":
    main()
