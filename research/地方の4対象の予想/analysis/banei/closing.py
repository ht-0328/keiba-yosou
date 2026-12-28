"""買った組の、締め切りのオッズ。買う時刻に見込んだ払戻が、締め切りまでにどれだけ動いたかと、締め切りの市場が見込む当たりの数を見る。

分析だけに使う（確定オッズは、予想と買い目の入力には使わない）。確定オッズの表は大きいので、買った組の分だけを写しの中に残し、2回目からはそれを読む。
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

import runs  # noqa: F401
import base
import evaluate_final as last
import kept
import market

KEYS = ["race_id", "ticket", "a", "b", "c"]
TICKETS = tuple(last.strategy.PLAN.tickets)


def pick(bets: pd.DataFrame, folder: Path) -> pd.DataFrame:
    """``folder`` の確定オッズの表（final-<券種>.parquet）から、買った組の分だけを取り出す（``final``）。"""
    races = list(bets["race_id"].unique())
    table = pd.concat([pd.read_parquet(folder / f"final-{ticket}.parquet", filters=[("race_id", "in", races)]).assign(ticket=ticket) for ticket in TICKETS], ignore_index=True)
    table = table.fillna({"b": 0, "c": 0}).astype({"a": int, "b": int, "c": int})
    return bets[KEYS].merge(table[[*KEYS, "odds"]].rename(columns={"odds": "final"}), on=KEYS, how="left", validate="one_to_one")


def with_close(bets: pd.DataFrame, finals: pd.DataFrame, strict: bool = True) -> pd.DataFrame:
    """``final``（締め切りのオッズ）と ``close``（締め切りの市場が見込む、当たる確率）の列を付ける。``strict`` なら、返還でない組のオッズが欠けていれば止まる。"""
    out = bets.merge(finals, on=KEYS, how="left", validate="one_to_one")
    if strict and out.loc[out["stake"] > 0, "final"].isna().any():
        raise ValueError("締め切りのオッズが無い買い目があります")
    return out.assign(close=out["ticket"].map(market.RATE) / out["final"])


def attach(bets: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """有力候補の買い目（3期間）に付ける。"""
    path = kept.MINE / f"closing-K{minutes}.parquet"
    if not path.exists():
        pick(bets, base.PROJECT / kept.PLACE / "data").to_parquet(path, index=False)
    return with_close(bets, pd.read_parquet(path))


def moved(part: pd.DataFrame) -> dict[str, float]:
    """締め切りまでの動き（どれも、平均どうしの比）と、当たりの数・見込みの当たりの数。"""
    hit, lost = part[part["hit"]], part[~part["hit"]]
    ratio = lambda some: some["final"].sum() / some["odds"].sum() if len(some) else float("nan")
    return {"点": len(part), "買った組": ratio(part), "当たった組": ratio(hit), "外れた組": ratio(lost), "当たり": len(hit), "市場の見込み": part["close"].sum(), "予想の見込み": part["p"].sum()}
