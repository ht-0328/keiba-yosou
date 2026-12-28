"""南関東の比べに使う表（買う時刻の1頭1行）と、手早い成績の数え方・試した形の記録。

ここの成績は「出走しなかった馬は返還（買った数に入れない）・単勝は確定の払戻」で、正式な精算（money.py）と同じ結果になる（tests で確かめる）。
"""

from __future__ import annotations

import csv
from functools import lru_cache

import numpy as np
import pandas as pd
import setup

import base
import common
import frame

P_MIN = 0.05
RATES = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 1.00)


@lru_cache(maxsize=1)
def races() -> pd.DataFrame:
    """作る・選ぶの、行われた南関東のレース（交流重賞は入らない）。"""
    table = pd.read_parquet(base.DATA / "races.parquet")
    first, end = setup.PERIODS["作る"][0], setup.PERIODS["選ぶ"][1]
    table = table[(table["target"] == setup.TARGET) & (table["date"] >= first) & (table["date"] < end)]
    held = set(pd.read_parquet(base.DATA / "payouts.parquet", columns=["race_id"])["race_id"])
    return table[table["race_id"].isin(held)].reset_index(drop=True)


def load(offset: int, win_drift: str = "") -> pd.DataFrame:
    """前の研究の予想（学びを移した予想・2段目のオッズの動き）と、勝ったときの動きを付けた、買う時刻の表。"""
    table = frame.deck(offset, "作る＋選ぶ")
    table = table[table["race_id"].isin(set(races()["race_id"])) & (table["age"] - offset <= base.STALE_MINUTES)]          # オッズの断面が古すぎるレースは予想しない（母数には残る）
    moved = pd.read_parquet(common.DATA / f"transfer-K{offset}-b5.parquet")
    table = table.merge(moved, on=["race_id", "horse_no"], how="left")
    path = setup.DATA / f"drift-K{offset}{win_drift}.parquet"
    if path.exists():
        table = table.merge(pd.read_parquet(path), on=["race_id", "horse_no"], how="left")
    for name in ("p_now", "p_close"):
        table[name] = frame.normalize_in_race(table.assign(**{name: table[name].fillna(1e-6)}), name)
    table["paid"] = np.where(table["ran"], table["win_payout"].fillna(0) / 100.0, np.nan)
    return table.reset_index(drop=True)


def best_of(table: pd.DataFrame, value: str, p: str = "p_close", p_min: float = P_MIN) -> pd.DataFrame:
    """レースごとに、値がいちばん高い馬（勝つ確率 ``p_min`` 以上）。"""
    pool = table[(table[p] >= p_min) & table[value].notna()]
    return pool.loc[pool.groupby("race_id")[value].idxmax()].assign(value=lambda t: t[value], prob=lambda t: t[p])


def line_for(best: pd.DataFrame, rate: float) -> float:
    """作る期間で、購入率が ``rate`` になる値の線。"""
    first, end = setup.PERIODS["作る"]
    total = int(races()["date"].between(first, end, inclusive="left").sum())
    values = best.loc[(best["race_date"] >= first) & (best["race_date"] < end), "value"]
    return float(values.nlargest(max(1, int(round(total * rate)))).min())


def cells(part: pd.DataFrame, total: int) -> dict[str, float]:
    """1つの期間の成績（``paid`` は 1 円あたりの払戻。返還は NaN）。"""
    paid = part["paid"].dropna()
    n = len(paid)
    if not n:
        return {"点": 0, "購入率": 0.0, "的中": np.nan, "回収率": np.nan, "除5": np.nan}
    return {"点": n, "購入率": n / max(total, 1), "的中": float((paid > 0).mean()), "回収率": float(paid.mean()), "除5": float((paid.sum() - paid.nlargest(5).sum()) / n)}


def spans(chosen: pd.DataFrame, names: dict[str, tuple[str, str]]) -> dict[str, dict[str, float]]:
    dates = races()["date"]
    return {name: cells(chosen[(chosen["race_date"] >= first) & (chosen["race_date"] < end)], int(((dates >= first) & (dates < end)).sum())) for name, (first, end) in names.items()}


def width(chosen: pd.DataFrame, period: str, rounds: int = 2000) -> tuple[float, float]:
    """回収率の 95% の幅（開催日ごとに再抽出）。"""
    first, end = setup.PERIODS[period]
    part = chosen[(chosen["race_date"] >= first) & (chosen["race_date"] < end) & chosen["paid"].notna()]
    days = part.groupby("race_date")["paid"].agg(["sum", "size"])
    if days.empty:
        return float("nan"), float("nan")
    draws = np.random.default_rng(1227).integers(0, len(days), size=(rounds, len(days)))
    back = days["sum"].to_numpy()[draws].sum(axis=1) / days["size"].to_numpy()[draws].sum(axis=1)
    return float(np.quantile(back, 0.025)), float(np.quantile(back, 0.975))


def text(stats: dict[str, float]) -> str:
    return f"{common.pct(stats['回収率'])}（{stats['点']}点・的中{common.pct(stats['的中'])}・除5 {common.pct(stats['除5'])}）"


def record(group: str, form: str, chosen: pd.DataFrame, note: str = "", points: float = 1.0) -> None:
    """試した形を 試した方式.csv に足す（作る・選ぶの2行）。同じ形をもう一度数えたときは書き直す。"""
    head = ["分類", "形", "期間", "レースか点", "購入率", "的中率", "回収率", "幅の下", "幅の上", "上位5件を除く", "ひとこと"]
    rows = []
    if setup.TRIED.exists():
        with setup.TRIED.open(encoding="utf-8-sig", newline="") as handle:
            rows = [row for row in list(csv.reader(handle))[1:] if (row[0], row[1]) != (group, form)]
    for period, stats in spans(chosen, setup.PERIODS).items():
        low, high = width(chosen, period)
        rows.append([group, form, period, stats["点"], common.pct(stats["購入率"] / points), common.pct(stats["的中"]), common.pct(stats["回収率"]), common.pct(low, 0), common.pct(high, 0), common.pct(stats["除5"]), note])
    with setup.TRIED.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows([head, *rows])
