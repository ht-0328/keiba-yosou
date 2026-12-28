"""決めた方式の買い目・予想できなかったレース・見送りの理由を、4対象の合算に使う決まった形で保存する。

出力（reports/地方の4対象の予想/data/）
- bets-南関東-<期間>-K<分>.parquet: race_id・ticket・a・b・c・stake・kind・confidence・rank・odds
  - rank: 軸の馬の、買う時刻の人気。単勝はその馬。枠単は1着の枠、枠連は2つの枠のうち、勝つ確率がいちばん高い馬。
  - odds: その組の、買う時刻のオッズ。枠単は、過去の発走前オッズが元データに無いので空（見積もりで埋めない）。
- missing-南関東-<期間>-K<分>.json: 予想できなかったレース → 理由
- skips-南関東-<期間>-K<分>.json: 見送ったレース → 理由
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import setup

import base
import decision

COLUMNS = ["race_id", "ticket", "a", "b", "c", "stake", "kind", "confidence", "rank", "odds"]
NO_RESULT = "払戻の記録が無い（中止・不成立か、元データの欠け。成績の母数には入れない）"
NO_ODDS = "発走前のオッズの記録が無い"


def heads(horses: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """（馬番 → 人気, 枠番 → その枠で勝つ確率がいちばん高い馬の 馬番 と確率）。どちらも race_id つきの索引。"""
    ranked = horses.assign(rank=horses.groupby("race_id")["win"].rank(method="first"))
    best = ranked.sort_values("p_close", ascending=False).drop_duplicates(["race_id", "frame_no"]).astype({"frame_no": int, "horse_no": int})
    return ranked.astype({"horse_no": int}).set_index(["race_id", "horse_no"])["rank"], best.set_index(["race_id", "frame_no"])[["horse_no", "p_close"]]


def with_facts(bets: pd.DataFrame, horses: pd.DataFrame, live: pd.DataFrame) -> pd.DataFrame:
    """買い目に、軸の馬の人気と、買う時刻のオッズを付ける。``live`` は枠連の買う時刻のオッズ（race_id・a・b・odds）。"""
    ranks, best = heads(horses)
    win = horses.astype({"horse_no": int}).set_index(["race_id", "horse_no"])["win"]
    pairs = live.set_index(["race_id", "a", "b"])["odds"]
    rank, odds = [], []
    for race, ticket, a, b in bets[["race_id", "ticket", "a", "b"]].itertuples(index=False, name=None):
        head = a
        if ticket in base.FRAME_TICKETS:
            sides = [a] if ticket == "枠単" else [a, b]
            head = max((best.loc[(race, side)] for side in sides), key=lambda row: row["p_close"])["horse_no"]
        rank.append(ranks.get((race, int(head)), np.nan))
        odds.append(win.get((race, a), np.nan) if ticket == "単勝" else pairs.get((race, min(a, b), max(a, b)), np.nan) if ticket == "枠連" else np.nan)
    return bets.assign(rank=rank, odds=odds)[COLUMNS]


def save(period: str, offset: int, races: pd.DataFrame, found: list[decision.Decision], missing: set[str], bets: pd.DataFrame, folder: Path = base.DATA) -> None:
    """``races`` は、その期間の全レース。3つの集まり（買った・見送った・予想できなかった）で全レースになることを確かめてから書く。"""
    ids, tail = set(races["race_id"]), f"{setup.TARGET}-{period}-K{offset}"
    skips = {item.race_id: "・".join(item.reasons) for item in found if item.race_id in ids and item.kind == decision.SKIP}
    finished = set(pd.read_parquet(base.DATA / "payouts.parquet", columns=["race_id"])["race_id"])
    lost = {race: NO_ODDS if race in finished else NO_RESULT for race in sorted(missing & ids)}
    inside = bets[bets["race_id"].isin(ids)].reset_index(drop=True)
    if set(inside["race_id"]) | set(skips) | set(lost) != ids or len(set(inside["race_id"])) + len(skips) + len(lost) != len(ids):
        raise ValueError(f"{tail}: 買った・見送った・予想できなかったレースの合計が、全レースと合いません")
    inside.to_parquet(folder / f"bets-{tail}.parquet", index=False)
    for name, table in (("missing", lost), ("skips", skips)):
        (folder / f"{name}-{tail}.json").write_text(json.dumps(table, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
