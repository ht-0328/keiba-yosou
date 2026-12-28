"""4対象の合算のために、決めた方式の買い目と、買い目を作れなかったレースの理由を、決まった形で保存する。

data/bets-交流重賞-<期間>-K<分>.parquet（1行 = 1点）と、data/missing-交流重賞-<期間>-K<分>.json（race_id → 理由。無くても空で書く）。
"""

from __future__ import annotations

import json

import pandas as pd

from g_common import base

import odds

COLUMNS = ["race_id", "ticket", "a", "b", "c", "stake", "kind", "confidence", "rank", "odds"]


def save(period: str, moment: str, bets: pd.DataFrame, missing: dict[str, str]) -> None:
    """``bets`` と ``missing`` は、ほかの期間のレースが混ざっていてもよい（期間の分だけ書く）。"""
    ids = set(odds.races(base.GRADED, period)["race_id"])
    mine = bets[bets["race_id"].isin(ids)][COLUMNS].sort_values(["race_id", "ticket", "a", "b", "c"])
    lost = {race: missing.get(race, "出走馬の表が無い") for race in sorted(ids - set(mine["race_id"]))}
    mine.to_parquet(base.DATA / f"bets-{base.GRADED}-{period}-K{moment}.parquet", index=False)
    (base.DATA / f"missing-{base.GRADED}-{period}-K{moment}.json").write_text(json.dumps(lost, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
