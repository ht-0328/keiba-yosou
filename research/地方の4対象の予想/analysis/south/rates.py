"""購入率の線の決め方と、買ったレースの成績の数え方（購入率の比べと、案の比べが使う）。

- 線: 「作る」の対象の全レース（払戻のあるレース）のうち、点の高い順にその割合だけ買う線。決めた線を「選ぶ」「最後」にそのまま当てる（購入率の線.json と同じ決め方）。
- 成績: 回収率・95% の幅（開催日ごとに再抽出）・払戻の上位5件を除いた回収率・的中率・純利益・最大連敗・最大の落ち込みは、正式な集計と同じ部品（前の研究の settle.py）で数える。
- 運を除いた回収率は、luck_free.py の当たる確率 × 確定オッズ の平均（評価だけに使う）。
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import setup  # noqa: F401  置き場の準備（共通部品を読み込めるようにする）

import base
import outcomes
import report
import seen
import settle as old

RATES = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
VENUES = report.VENUE          # 競馬場コード → 名前


@lru_cache(maxsize=1)
def held() -> pd.DataFrame:
    """払戻のあるレース（母数）。"""
    races = seen.races()
    finished = set(pd.read_parquet(base.DATA / "payouts.parquet", columns=["race_id"])["race_id"])
    return races[races["race_id"].isin(finished)].reset_index(drop=True)


@lru_cache(maxsize=None)
def universe(period: str) -> old.Universe:
    some = held()[held()["period"] == period]
    return old.Universe(pd.DataFrame({"race_id": some["race_id"], "race_date": some["date"]}))


def lines(scores: pd.Series) -> dict[float, float]:
    """購入率 → 点の線（「作る」で決める）。買う組のあるレースが足りない購入率は、買えるレースの全部（−∞）。"""
    build = set(universe("作る").races["race_id"])
    made, total = scores[scores.index.isin(build)].sort_values(ascending=False), len(build)
    return {rate: float(made.iloc[round(total * rate) - 1]) if round(total * rate) <= len(made) else -np.inf for rate in RATES}


def luck_free(bought: pd.DataFrame) -> float:
    some = bought[(bought["stake"] > 0) & bought["mix"].notna() & bought["final"].notna()]
    return float((some["mix"] * some["final"] * some["stake"]).sum() / some["stake"].sum()) if len(some) else float("nan")


def stats(bought: pd.DataFrame, period: str) -> dict[str, float]:
    """1つの期間の成績。"""
    return stats_in(bought, universe(period))


def stats_in(bought: pd.DataFrame, field: old.Universe) -> dict[str, float]:
    """``bought`` は outcomes の表から選んだ組（stake・back・mix・final を持つ）。母数 ``field`` のレースだけの成績。"""
    some = bought[bought["race_id"].isin(set(field.races["race_id"]))]
    some = some.assign(paid=some["back"] * some["stake"], payout=some["back"] * 100.0)
    values = old.summary(some, field)
    low, high = old.interval(old.day_frame(some, field))
    return {"レース": values["購入レース"], "対象": values["対象レース"], "購入率": values["購入率"], "平均点数": values["平均点数"], "的中率": values["レースの的中率"], "回収率": values["回収率"], "下": low, "上": high,
            "除5": values["払戻の上位5件を除いた回収率"], "購入額": values["購入額"], "純利益": values["純利益"], "最大の落ち込み": values["最大の落ち込み"], "最大連敗": values["最大連敗"], "運を除く": luck_free(some)}


def with_score(picks: pd.DataFrame, scores: pd.Series) -> pd.DataFrame:
    return picks.assign(score=picks["race_id"].map(scores))


def outcome_rows(offset: int, picks: pd.DataFrame) -> pd.DataFrame:
    """買う組に、結果の列（stake・back・mix・final・period）を付ける。"""
    return picks[seen.KEYS].merge(outcomes.table(offset)[[*seen.KEYS, "stake", "back", "won", "p", "pay", "ev", "q", "mix", "final", "period", "date", "refunded"]], on=seen.KEYS, how="left")
