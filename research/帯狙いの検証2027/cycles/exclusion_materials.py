"""競走馬除外情報（出馬投票をしたが、抽選や優先順位で出られなかった馬）から作る材料。木曜か金曜に分かる情報だけで、そのレースの結果を含まない。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..analysis.paths import CACHE
from .research_period import check_research_dates

_FOLDER = CACHE / "研究用の元データ"
#: 材料の列の名前: 前走から今回までに別のレースを除外された回数・今回の前 7日以内に別のレースを除外された印。
SINCE_LAST, THIS_WEEK = "除外_前走からの回数", "除外_同じ週"
COLUMNS = [SINCE_LAST, THIS_WEEK]
#: 出走区分のうち、除外（締切での除外・再投票での除外）。
EXCLUDED_KINDS = ("2", "5")
_MAX_COUNT, _NEW_HORSE_DAYS, _WEEK_DAYS = 3, 60, 7


def exclusion_materials(horses: pd.DataFrame, runs: pd.DataFrame | None = None, votes: pd.DataFrame | None = None) -> pd.DataFrame:
    """``horses``（race_id・date・no）と同じ行の並びで、``COLUMNS`` を付けた表を返す。

    ``runs`` は出走の表（race_id・race_date・horse_no・horse_id・ran）、``votes`` は除外情報の表（race_id・race_date・horse_id・entry_kind）。省くと、とっておいた表を読む。
    数えるのは、開催日が前走より後で今回以前の、今回とは別のレースの除外だけ（前走の無い馬は、今回より前の 60日間）。
    """
    runs = pd.read_parquet(_FOLDER / "出走.parquet", columns=["race_id", "race_date", "horse_no", "horse_id", "ran"]) if runs is None else runs
    votes = pd.read_parquet(_FOLDER / "除外.parquet", columns=["race_id", "race_date", "horse_id", "entry_kind"]) if votes is None else votes
    entries = runs.assign(day=pd.to_datetime(runs["race_date"]), no=runs["horse_no"].astype(int)).sort_values(["horse_id", "day", "race_id"], kind="stable")
    started = entries["day"].where(entries["ran"].astype(bool))
    entries["last_day"] = started.groupby(entries["horse_id"]).ffill().groupby(entries["horse_id"]).shift(1)          # 今回より前に走った、いちばん新しい日
    excluded = votes[votes["entry_kind"].isin(EXCLUDED_KINDS)].drop_duplicates(["race_id", "horse_id"])
    excluded = pd.DataFrame({"horse_id": excluded["horse_id"], "excluded_race": excluded["race_id"], "excluded_day": pd.to_datetime(excluded["race_date"])})
    pairs = entries[["race_id", "no", "horse_id", "day", "last_day"]].merge(excluded, on="horse_id", how="inner")
    after = pairs["last_day"].fillna(pairs["day"] - pd.Timedelta(days=_NEW_HORSE_DAYS + 1))
    pairs = pairs[(pairs["excluded_day"] <= pairs["day"]) & (pairs["excluded_race"] != pairs["race_id"])].assign(
        since=lambda part: (part["excluded_day"] > after.reindex(part.index)).astype(float), week=lambda part: (part["excluded_day"] >= part["day"] - pd.Timedelta(days=_WEEK_DAYS)).astype(float))
    counted = pairs.groupby(["race_id", "no"]).agg(since=("since", "sum"), week=("week", "max"))
    out = horses[["race_id", "date", "no"]].merge(counted, left_on=["race_id", "no"], right_index=True, how="left")
    out[SINCE_LAST], out[THIS_WEEK] = np.minimum(out.pop("since").fillna(0.0), _MAX_COUNT), out.pop("week").fillna(0.0)
    check_research_dates(out["date"], "除外情報の材料")
    return out
