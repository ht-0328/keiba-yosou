"""ほかの担当が報告した「今の方式」の成績を、別の精算（plain_settle）で数え直して突き合わせる。最後の評価の期間は読まない。

    uv run python "research/地方の4対象の予想/analysis/audit/a08_recount.py"

- 南関東（south/01）と交流重賞（graded/02）は、前の研究の a02 の買い目を同じ条件で作り直し、払戻の表の組番の文字と、出走馬の異常区分だけで精算する。
- 「行われたのに予想の表に無いレース」を、理由（断面が無い・表の作り方で落ちた）に分けて数える。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import base  # noqa: E402
import a02_current_diag as current  # noqa: E402
import common  # noqa: E402
import pandas as pd  # noqa: E402
import plain_settle  # noqa: E402

KEYS = ["a", "b", "c"]


def books(races: set[str]) -> dict[str, plain_settle.Race]:
    """レースごとの、検算に使う中身。払戻は、この研究の払戻の表から組番の文字に直して作る。"""
    paid = pd.read_parquet(base.DATA / "payouts.parquet", filters=[("race_id", "in", list(races))])
    horses = pd.read_parquet(base.DATA / "entries.parquet", columns=["race_id", "horse_no", "frame", "abnormal"], filters=[("race_id", "in", list(races))])
    out = {race: plain_settle.Race({}, {}) for race in races}
    for race, ticket, a, b, c, value in paid[["race_id", "ticket", *KEYS, "payout"]].itertuples(index=False):
        name = plain_settle.text(ticket, (a, b, c)) if a else "0" * (plain_settle.WIDTH.get(ticket, 2) * base.SIZE[ticket])
        out[race].paid[(ticket, name)] = int(value)
    for race, horse, frame, abnormal in horses.itertuples(index=False):
        out[race].frame[int(horse)] = int(frame)
        if str(abnormal) in plain_settle.GONE:
            out[race].gone.add(int(horse))
    refunds = pd.read_parquet(base.DATA / "refunds.parquet", filters=[("race_id", "in", list(races))])
    for race, number, kind in refunds[["race_id", "number", "kind"]].itertuples(index=False):
        if kind == "馬":
            out[race].sold_after.add(int(number))
    return out


def recount(bets: pd.DataFrame) -> dict[str, float]:
    """1点 100 円。返還の点は買った額に入れない。"""
    book = books(set(bets["race_id"]))
    stake = back = 0
    hits: set[str] = set()
    for race, ticket, a, b, c in bets[["race_id", "ticket", *KEYS]].itertuples(index=False):
        if plain_settle.is_refund(ticket, (a, b, c), book[race]):
            continue
        value = plain_settle.payout(ticket, (a, b, c), book[race])
        stake, back = stake + 100, back + value
        if value:
            hits.add(race)
    return {"レース": bets["race_id"].nunique(), "買った額": stake, "払戻": back, "的中レース": len(hits), "回収率": back / stake if stake else float("nan")}


def main() -> None:
    common.lower_priority()
    horses, _, _ = current.load()
    chosen = current.picks(horses, current.Rule())
    races = pd.read_parquet(base.DATA / "races.parquet", columns=["race_id", "date", "target"])
    held = set(pd.read_parquet(base.DATA / "payouts.parquet", columns=["race_id"])["race_id"])
    for target in (base.SOUTH, base.GRADED):
        for period in ("作る", "選ぶ"):
            first, end = base.PERIODS[target][period]
            ids = set(races.loc[(races["target"] == target) & (races["date"] >= first) & (races["date"] < end), "race_id"])
            part = chosen[chosen.index.isin(ids)]
            if part.empty:
                continue
            print(target, period, "対象", len(ids), "行われた", len(ids & held), "行われたのに表に無い", len((ids & held) - set(part.index)))
            for name, some in (("線つき", part[part["battle"]]), ("全レース", part)):
                if len(some):
                    print("  ", name, recount(current.tickets(some)))


if __name__ == "__main__":
    main()
