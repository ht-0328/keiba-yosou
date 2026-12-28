"""決めた判断（strategy.decide）を全レースに当て、共通の精算と報告で数える部品。作る・選ぶ・最後のどれも、ここを通る。"""

from __future__ import annotations

from collections import Counter

import pandas as pd

import runs  # noqa: F401
import base
import decision
import money
import odds
import report
import saved
import strategy


def decisions(period: str, horses: pd.DataFrame, table: pd.DataFrame, book: money.Book, plan: strategy.Plan = strategy.PLAN, budget: int | None = None,
              backup: tuple[pd.DataFrame, pd.DataFrame] | None = None) -> tuple[list[decision.Decision], dict[str, str]]:
    """期間の全レースの判断と、予想できなかったレースの理由。``backup`` は、オッズが古いか無いレースの印に使う、オッズを使わない形の（馬の表, 組の表）。"""
    ids = set(odds.races(base.BANEI, period)["race_id"]) & set(book.payouts["race_id"])
    on_sale = book.sold[(book.sold["sold"] == 1) & book.sold["race_id"].isin(ids)].groupby("race_id")["ticket"].agg(list)
    out, seen = [], set()
    for (some_horses, some_table), stale in [((horses, table), False), *([(backup, True)] if backup else [])]:
        wanted = ids - seen
        tables = dict(tuple(some_table[some_table["race_id"].isin(wanted) & some_table["ticket"].isin(list(plan.tickets))].groupby("race_id", sort=False)))
        for race_id, part in some_horses[some_horses["race_id"].isin(wanted)].groupby("race_id", sort=False):
            if race_id not in tables:
                continue
            made = strategy.decide(race_id, part, tables[race_id], on_sale.get(race_id, []), plan, budget, stale)
            wrong = decision.problems(made, dict(zip(part["horse_no"].astype(int), part["waku"].astype(int))), on_sale.get(race_id, []))
            if wrong:
                raise ValueError(f"{race_id}: {wrong}")
            out.append(made)
            seen.add(race_id)
    return out, {race: "買う時刻のオッズか独自予想がそろわない" for race in ids - seen}


def evaluate(title: str, period: str, made: list[decision.Decision], missing: dict[str, str], book: money.Book, table: pd.DataFrame | None = None, horses: pd.DataFrame | None = None) -> report.Result:
    bets = decision.bet_table(made)
    if table is not None and len(bets):          # オッズ帯は、買う時刻に見込んだ払戻で分ける
        bets = bets.merge(table[["race_id", "ticket", "a", "b", "c", "odds_hat"]].rename(columns={"odds_hat": "odds"}).astype({"a": int, "b": int, "c": int}), on=["race_id", "ticket", "a", "b", "c"], how="left")
    if horses is not None and len(bets):         # 人気は、軸の馬（組の中で勝つ確率がいちばん高い馬）の、買う時刻の人気
        bets["rank"] = saved.with_axis(bets, horses)
    return report.evaluate(title, odds.races(base.BANEI, period), bets, book, set(missing))


def mark_table(period: str, made: list[decision.Decision], horses: pd.DataFrame, book: money.Book) -> pd.DataFrame:
    """印ごとの、勝率・連対率・3着以内率・単勝と複勝の回収率・平均人気・平均オッズ（買う時刻の）。"""
    rows = pd.DataFrame([(one.race_id, number, mark) for one in made for number, mark in one.marks.items()], columns=["race_id", "horse_no", "mark"])
    info = horses[["race_id", "horse_no", "win", "place", "abnormal", "p", "m"]].copy()
    info["rank"] = info.groupby("race_id")["win"].rank(method="first")
    table = rows.merge(info, on=["race_id", "horse_no"])
    for ticket in ("単勝", "複勝"):
        sold = set(book.sold.loc[(book.sold["ticket"] == ticket) & (book.sold["sold"] == 1), "race_id"])
        bets = table.loc[table["race_id"].isin(sold), ["race_id", "horse_no"]].rename(columns={"horse_no": "a"}).assign(ticket=ticket, b=0, c=0, stake=100)
        done = money.settle(bets, book)
        back = done.set_index(["race_id", "a"])["paid"].where(~done.set_index(["race_id", "a"])["refunded"]) / 100
        table[ticket] = back.reindex(pd.MultiIndex.from_frame(table[["race_id", "horse_no"]])).to_numpy()
    ran = ~table["abnormal"].isin((1, 2, 3))
    table = table[ran].assign(first=lambda t: t["place"] == 1, second=lambda t: t["place"] <= 2, third=lambda t: t["place"] <= 3)
    out = table.groupby("mark").agg(頭数=("race_id", "size"), 勝率=("first", "mean"), 連対率=("second", "mean"), 三着以内率=("third", "mean"), 単勝の回収率=("単勝", "mean"), 複勝の回収率=("複勝", "mean"),
                                    平均人気=("rank", "mean"), 平均オッズ=("win", "mean"), 予想の勝率=("p", "mean"))
    return out.reindex([mark for mark in decision.MARKS if mark in out.index])


def skip_reasons(made: list[decision.Decision]) -> Counter:
    return Counter(one.reasons[0].split("（")[0] for one in made if one.kind == decision.SKIP)


def by_confidence(result: report.Result) -> pd.DataFrame:
    done = result.settled[result.settled["stake"] > 0]
    race = done.groupby("race_id").agg(confidence=("confidence", "first"), stake=("stake", "sum"), paid=("paid", "sum"))
    out = race.groupby("confidence").agg(レース=("stake", "size"), 的中率=("paid", lambda values: float((values > 0).mean())), 購入額=("stake", "sum"), 払戻額=("paid", "sum"))
    out["回収率"] = out["払戻額"] / out["購入額"]
    return out


