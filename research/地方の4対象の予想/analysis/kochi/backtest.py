"""高知ファイナルの成績を数える部品: 全レースの判断（strategy.decide）を作り、検査して、report.py の表にする。

- オッズの断面のあるレースは「通常」。無い・古いレースは「代替」（材料から見込んだ売れ方。no_odds.py）。確定オッズは使わない。
- 同じ部品で「作る」「選ぶ」と「最後」を数える（evaluate_final.py）。
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass

import here
import base
import common
import decision
import market
import money
import numpy as np
import odds
import pandas as pd
import race_view
import report
import strategy

MARK_ORDER = ("◎", "○", "▲", "△", "☆", "注", "消")


@dataclass
class Board:
    """1つの時刻の、全レースの材料。"""

    minutes: int
    races: pd.DataFrame                       # 対象の全レース（中止も入る）
    normal: list[race_view.RaceView]
    fallback: list[race_view.RaceView]        # オッズの無い・古いレース
    frames: dict[str, dict[int, int]]         # レース → 走る馬の 馬番 → 枠番
    sold: dict[str, set[str]]
    book: money.Book

    @property
    def views(self) -> list[tuple[race_view.RaceView, bool]]:
        return sorted([(view, False) for view in self.normal] + [(view, True) for view in self.fallback], key=lambda pair: pair[0].race_id)


def board(minutes: int, period: str, rows: pd.DataFrame, scores: pd.DataFrame, spare: pd.DataFrame, powers: dict, everything: bool = False) -> Board:
    """``rows`` は market.finals の表、``scores`` は本命の点数、``spare`` は代替の点数（odds の列つき・全レース）。``everything`` は、全レースを代替にする（オッズが取れない日の成績を見るため）。"""
    races = odds.races(here.TARGET, period)
    book = money.Book.read()
    mine = book.sold[book.sold["race_id"].isin(set(races["race_id"]))]
    sold = mine[mine["sold"] == 1].groupby("race_id")["ticket"].agg(set).to_dict()
    rows = rows[rows["race_id"].isin(set(races["race_id"]) & set(sold))]
    live = rows[(rows["source"] == market.LIVE) & (not everything)]
    rest = rows[~rows["race_id"].isin(set(live["race_id"]))].drop(columns=["odds", "place_low"])
    normal = race_view.views(live, scores, powers, sold)
    fallback = race_view.views(rest.assign(place_low=np.nan), spare, powers, sold) if len(rest) else []
    frames = {view.race_id: dict(zip(view.numbers.tolist(), view.frames.tolist())) for view in [*normal, *fallback]}
    return Board(minutes, races, normal, fallback, frames, sold, book)


def decided(table: Board, decide: Callable = strategy.decide, **options) -> list[decision.Decision]:
    """全レースの判断。出してはいけない判断が1つでもあれば止める。"""
    out = []
    for view, fallback in table.views:
        found = decide(view, fallback=fallback, **options)
        wrong = decision.problems(found, table.frames[view.race_id], table.sold[view.race_id])
        if wrong:
            raise ValueError(f"{view.race_id}: {wrong}")
        out.append(found)
    return out


def bet_table(table: Board, decisions: list[decision.Decision]) -> pd.DataFrame:
    """精算に渡す表。rank = 軸の馬（◎）の買う時刻の人気（代替は、売れ方の見込みでの順位）、odds = 組のオッズの見積もり。"""
    bets = decision.bet_table(decisions)
    views = {view.race_id: view for view, _ in table.views}
    places = {race: {int(number): at for at, number in enumerate(view.numbers)} for race, view in views.items()}
    combos = [tuple(places[race][number] for number in (a, b, c) if number) for race, a, b, c in bets[["race_id", "a", "b", "c"]].itertuples(index=False)]
    heads = {one.race_id: int(views[one.race_id].rank[places[one.race_id][next(number for number, mark in one.marks.items() if mark == "◎")]]) for one in decisions}
    return bets.assign(rank=bets["race_id"].map(heads).astype(int),
                       odds=[float(views[race].price(ticket)[combo]) for race, ticket, combo in zip(bets["race_id"], bets["ticket"], combos)])


def save_for_total(table: Board, bets: pd.DataFrame, period: str, dates: Callable[[pd.Series], pd.Series] | None = None) -> None:
    """4対象の合算のための保存: 買い目の表と、買い目を作れなかったレースの理由（無くても書く）。"""
    races = table.races[dates(table.races["date"])] if dates else table.races
    some = bets[bets["race_id"].isin(set(races["race_id"]))]
    some[["race_id", "ticket", "a", "b", "c", "stake", "kind", "confidence", "rank", "odds"]].to_parquet(base.DATA / f"bets-{here.TARGET}-{period}-K{table.minutes}.parquet", index=False)
    left = races[~races["race_id"].isin(set(some["race_id"]))]
    missing = {race: "中止" if stage == report.CANCELLED else "発売と結果の表に行が無い（結果の欠け）" for race, stage in zip(left["race_id"], left["stage"])}
    (base.DATA / f"missing-{here.TARGET}-{period}-K{table.minutes}.json").write_text(json.dumps(missing, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")


def within(table: Board, bets: pd.DataFrame, title: str, mask: Callable[[pd.Series], pd.Series] | None = None, races: set[str] | None = None) -> report.Result:
    """期間（日付の条件）かレースの集まりで切った成績。"""
    chosen = table.races[mask(table.races["date"])] if mask else table.races
    chosen = chosen[chosen["race_id"].isin(races)] if races is not None else chosen
    some = bets[bets["race_id"].isin(set(chosen["race_id"]))]
    if some.empty:
        return report.Result(title, {"対象レース": len(chosen)}, some, chosen)
    return report.evaluate(title, chosen, some, table.book)


def mark_rows(table: Board, decisions: list[decision.Decision]) -> pd.DataFrame:
    """印を付けた馬の1頭ずつの結果（返還の馬は入れない）。単勝・複勝の払戻は 100 円あたり。"""
    views = {view.race_id: view for view, _ in table.views}
    paid = {(race, ticket, a): value for race, ticket, a, value in table.book.payouts.loc[table.book.payouts["ticket"].isin(["単勝", "複勝"]), ["race_id", "ticket", "a", "payout"]].itertuples(index=False)}
    top = table.book.payouts[(table.book.payouts["ticket"] == "3連単") & (table.book.payouts["a"] > 0)]
    second, third = set(zip(top["race_id"], top["b"])), set(zip(top["race_id"], top["c"]))
    gone = set(map(tuple, table.book.refunds.loc[table.book.refunds["kind"] == "馬", ["race_id", "number"]].to_numpy()))
    rows = []
    for one in decisions:
        view = views[one.race_id]
        at = {int(number): index for index, number in enumerate(view.numbers)}
        for number, mark in one.marks.items():
            if (one.race_id, number) in gone:
                continue
            win, place = paid.get((one.race_id, "単勝", number), 0.0), paid.get((one.race_id, "複勝", number), 0.0)
            rows.append({"race_id": one.race_id, "印": mark, "1着": win > 0, "2着まで": win > 0 or (one.race_id, number) in second, "3着まで": win > 0 or (one.race_id, number) in second or (one.race_id, number) in third,
                         "単勝": win, "複勝": place, "人気": view.rank[at[number]], "オッズ": view.win[at[number]]})
    return pd.DataFrame(rows)


def mark_table(rows: pd.DataFrame) -> list[list[str]]:
    out = []
    for mark in MARK_ORDER:
        part = rows[rows["印"] == mark]
        if len(part):
            out.append([mark, f"{len(part):,}", *[common.pct(part[name].mean()) for name in ("1着", "2着まで", "3着まで")], common.pct(part["単勝"].mean() / 100), common.pct(part["複勝"].mean() / 100), f"{part['人気'].mean():.1f}", f"{part['オッズ'].mean():.1f}"])
    return out


MARK_HEAD = ["印", "頭数", "勝率", "連対率", "3着以内率", "単勝の回収率", "複勝の回収率", "平均人気", "平均オッズ"]
