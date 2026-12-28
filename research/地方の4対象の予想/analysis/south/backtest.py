"""決めた形を、1レースずつ strategy.decide に通し、出してよいかの検査（decision.problems）をしてから、money.py で精算する。

入力は「盤」（board.build）と「候補」（terms.build → pricing）。期間やファイルの読み書きはここでは決めない（evaluate.py と evaluate_final.py が渡す）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import setup

import base
import decision
import money
import report
import strategy

HORSE = ["horse_no", "frame", "p", "market", "odds", "rank"]
OPTION = ["ticket", "a", "b", "p", "ev"]
EMPTY = pd.DataFrame(columns=OPTION)


@dataclass(frozen=True)
class Inputs:
    """判断に渡す、買う時刻に見えている表（レースごとに分けたもの）。"""

    horses: dict[str, pd.DataFrame]
    options: dict[str, pd.DataFrame]
    sold: dict[str, frozenset[str]]
    stale: set[str]


def inputs(horses: pd.DataFrame, priced: pd.DataFrame, races: pd.DataFrame, old: pd.DataFrame) -> Inputs:
    """``old`` は、オッズが古いレースの盤（予想は付くが、候補は無いので必ず見送る）。"""
    single = priced.loc[priced["ticket"] == "単勝", ["race_id", "a", "p"]].rename(columns={"a": "horse_no"})
    columns = ["race_id", "horse_no", "frame_no", "m_close", "win"]
    table = pd.concat([horses[columns].merge(single, on=["race_id", "horse_no"]), old[[*columns, "p_close"]].rename(columns={"p_close": "p"})], ignore_index=True)
    table = table.rename(columns={"frame_no": "frame", "m_close": "market", "win": "odds"}).astype({"horse_no": int, "frame": int})
    table["rank"] = table.groupby("race_id")["odds"].rank(method="first").astype(int)
    on_sale = pd.read_parquet(base.DATA / "sold.parquet")
    on_sale = on_sale[on_sale["race_id"].isin(set(races["race_id"])) & (on_sale["sold"] == 1)]
    return Inputs({race: some[HORSE].reset_index(drop=True) for race, some in table.groupby("race_id")}, {race: some[OPTION].reset_index(drop=True) for race, some in priced.groupby("race_id")},
                  {race: frozenset(some) for race, some in on_sale.groupby("race_id")["ticket"]}, set(old["race_id"]))


def decisions(given: Inputs, races: pd.DataFrame, rule: strategy.Rule) -> tuple[list[decision.Decision], set[str]]:
    """全レースの判断と、表が無くて判断できなかったレース。検査に通らない判断が1つでもあれば止める。"""
    out, missing = [], set()
    for race in races["race_id"]:
        horses = given.horses.get(race)
        if horses is None:
            missing.add(race)
            continue
        found = strategy.decide(race, horses, given.options.get(race, EMPTY), given.sold.get(race, frozenset()), rule, stale=race in given.stale)
        wrong = decision.problems(found, dict(zip(horses["horse_no"], horses["frame"])), given.sold.get(race, frozenset()))
        if wrong:
            raise ValueError(f"{race}: {wrong}")
        out.append(found)
    return out, missing


def bets_only(given: Inputs, races: pd.DataFrame, rule: strategy.Rule) -> pd.DataFrame:
    """買い目だけの表（印と理由を作らない分だけ速い）。strategy.decide と同じ買い目になる（買う組と賭け金は同じ関数）。形を替えて何度も数えるときに使う。"""
    parts = []
    for race in races["race_id"]:
        options = given.options.get(race)
        if options is None or race in given.stale:
            continue
        good = strategy.options_for(options, given.sold.get(race, frozenset()), rule)
        if len(good) and strategy.race_score(good) >= rule.score_min:
            parts.append(good[["ticket", "a", "b"]].assign(race_id=race, c=0, stake=strategy.stakes(good, rule)))
    return pd.concat(parts, ignore_index=True)


def result(title: str, found: list[decision.Decision], missing: set[str], races: pd.DataFrame, book: money.Book) -> report.Result:
    """``races`` の期間だけの成績。"""
    ids = set(races["race_id"])
    return report.evaluate(title, races, decision.bet_table([item for item in found if item.race_id in ids]), book, missing & ids)


def marks_table(found: list[decision.Decision], horses: pd.DataFrame, bought_only: bool) -> pd.DataFrame:
    """印ごとの成績（勝率・連対率・3着以内率・単勝と複勝の回収率・平均人気・平均オッズ）。走らなかった馬は数えない。"""
    rows = [(item.race_id, no, mark) for item in found if not (bought_only and item.kind == decision.SKIP) for no, mark in item.marks.items()]
    table = pd.DataFrame(rows, columns=["race_id", "horse_no", "mark"]).merge(horses, on=["race_id", "horse_no"])
    table = table[table["ran"]]
    finish = table["finish"].where(table["finish"] > 0, 99).fillna(99)
    table = table.assign(first=finish == 1, second=finish <= 2, third=finish <= 3, win_back=table["win_payout"].fillna(0) / 100, place_back=table["place_payout"].fillna(0) / 100, count=1)
    out = table.groupby("mark").agg(頭数=("count", "sum"), 勝率=("first", "mean"), 連対率=("second", "mean"), 三着内率=("third", "mean"), 単勝回収率=("win_back", "mean"), 複勝回収率=("place_back", "mean"),
                                    平均人気=("popularity", "mean"), 平均オッズ=("win_odds", "mean"))
    return out.reindex([mark for mark in decision.MARKS if mark in out.index])


def skip_reasons(found: list[decision.Decision]) -> dict[str, int]:
    kinds = {"オッズが古い": "オッズが古い", "期待値": "期待値が線に届く組が無い", "期待の利益": "期待の利益が線に届かない"}
    texts = [next((name for word, name in kinds.items() if item.reasons[0].startswith(word)), item.reasons[0]) for item in found if item.kind == decision.SKIP]
    return {name: texts.count(name) for name in dict.fromkeys(texts)}
