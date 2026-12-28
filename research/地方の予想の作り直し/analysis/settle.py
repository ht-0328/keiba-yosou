"""買い目の精算と成績の集計（どの買い方も、同じこの部品で数える）。

買い目の表（1行 = 1点）:
    race_id（文字列）・ticket（券種の名前）・a・b・c（馬番。使わない欄は 0。順番の無い券種は小さい順）・stake（円）
    ほかの列（人気・オッズ帯など）は、切り口ごとの集計にそのまま使える。

払戻の表（1行 = 的中の1組）: race_id・ticket・a・b・c・payout（100円あたりの払戻、円）。同着で的中の組が増えても、行が増えるだけ。
返還の表（1行 = 返還になる馬）: race_id・horse_no。買ったあとに取消・除外になった馬を含む買い目は、買わなかったものとして外し、点数を別に数える。

回収率は「払戻の合計 ÷ 買った額の合計」。日ごとの回収率の平均は使わない。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

#: 順番を問わない券種（馬番を小さい順にそろえて突き合わせる）。
UNORDERED = ("馬連", "ワイド", "3連複", "枠連")
TICKETS = ("単勝", "複勝", "枠連", "馬連", "ワイド", "馬単", "3連複", "3連単")
KEYS = ["race_id", "ticket", "a", "b", "c"]


def normalized(bets: pd.DataFrame) -> pd.DataFrame:
    """順番を問わない券種の馬番を小さい順にそろえ、同じ組が2回あれば賭け金を足す。"""
    out = bets.copy()
    for column in ("b", "c"):
        if column not in out:
            out[column] = 0
    out[["a", "b", "c"]] = out[["a", "b", "c"]].fillna(0).astype("int64")
    unordered = out["ticket"].isin(UNORDERED).to_numpy()
    numbers = out[["a", "b", "c"]].to_numpy()
    used = np.where(numbers > 0, numbers, 10 ** 6)
    ordered = np.sort(used, axis=1)
    ordered = np.where(ordered == 10 ** 6, 0, ordered)
    out[["a", "b", "c"]] = np.where(unordered[:, None], ordered, numbers)
    return out


def settle(bets: pd.DataFrame, payouts: pd.DataFrame, refunds: pd.DataFrame | None = None) -> pd.DataFrame:
    """買い目の表に、返還（``refunded``）と払戻（``paid``。円）の列を足す。返還の買い目は ``stake`` を 0 にして ``refunded_stake`` に移す。"""
    out = normalized(bets)
    out["race_id"] = out["race_id"].astype(str)
    pay = payouts.assign(race_id=payouts["race_id"].astype(str))
    out = out.merge(pay[[*KEYS, "payout"]], on=KEYS, how="left")
    out["payout"] = out["payout"].fillna(0.0)
    refunded = np.zeros(len(out), dtype=bool)
    if refunds is not None and len(refunds):
        gone = set(zip(refunds["race_id"].astype(str), refunds["horse_no"].astype(int)))
        # 返還の馬がいるレースの買い目だけを調べる（返還は少ないので、全部の行を回さない）
        suspect = np.flatnonzero(out["race_id"].isin({race for race, _ in gone}).to_numpy())
        races = out["race_id"].to_numpy()[suspect]
        for column in ("a", "b", "c"):
            nos = out[column].to_numpy()[suspect]
            refunded[suspect] |= np.fromiter(((race, int(no)) in gone for race, no in zip(races, nos)), dtype=bool, count=len(suspect))
        # 枠連の a・b は枠番（馬番でない）。枠の馬が全部いなくなったときだけ返還なので、ここでは返還にしない
        refunded &= (out["ticket"] != "枠連").to_numpy()
    out["refunded"] = refunded
    out["refunded_stake"] = np.where(refunded, out["stake"], 0.0)
    out["stake"] = np.where(refunded, 0.0, out["stake"])
    out["paid"] = out["payout"] * out["stake"] / 100.0
    return out


@dataclass(frozen=True)
class Universe:
    """対象のレース（1行 = 1レース。``race_id``・``race_date``・``predictable``（予想できたか）と、切り口の列）。買わないレースも数に入れる。"""

    races: pd.DataFrame

    def days(self) -> pd.Index:
        return pd.Index(sorted(self.races["race_date"].unique()))


def _streak(flags: np.ndarray) -> int:
    """真が続くいちばん長い数。"""
    longest = current = 0
    for flag in flags:
        current = current + 1 if flag else 0
        longest = max(longest, current)
    return longest


def summary(settled: pd.DataFrame, universe: Universe) -> dict[str, float]:
    """1つの買い方の成績（利用者の指示の「必ず提出する検証結果」の、購入機会・的中成績・収益性）。"""
    races = universe.races
    bought = settled[settled["stake"] > 0]
    days_all = universe.days()
    per_race = bought.groupby("race_id").agg(stake=("stake", "sum"), paid=("paid", "sum"), points=("stake", "size"))
    per_race = per_race.join(races.set_index("race_id")[["race_date"]], how="left").sort_values(["race_date"]).reset_index()
    per_race = per_race.sort_values(["race_date", "race_id"])
    per_day = per_race.groupby("race_date").agg(stake=("stake", "sum"), paid=("paid", "sum"), races=("race_id", "size"), hits=("paid", lambda v: int((v > 0).sum())))
    per_day = per_day.reindex(days_all).fillna(0.0)
    stake, paid = float(bought["stake"].sum()), float(bought["paid"].sum())
    hit_rows = bought[bought["paid"] > 0]
    profit = (per_race["paid"] - per_race["stake"]).to_numpy()
    running = np.cumsum(profit)
    drawdown = float((np.maximum.accumulate(np.concatenate([[0.0], running])) - np.concatenate([[0.0], running])).max()) if len(running) else 0.0
    month = pd.Series(per_day.index.astype(str).str[:7], index=per_day.index)
    per_month = per_day.groupby(month).sum()
    active_months = per_month[per_month["stake"] > 0]
    active_days = per_day[per_day["stake"] > 0]
    out = {
        "対象レース": float(len(races)),
        "予想できたレース": float(races["predictable"].sum()) if "predictable" in races else float(len(races)),
        "購入レース": float(len(per_race)),
        "購入率": len(per_race) / max(len(races), 1),
        "1日の購入レース": len(per_race) / max(len(days_all), 1),
        "開催日": float(len(days_all)),
        "買った日": float((per_day["stake"] > 0).sum()),
        "買い目の無い日": float((per_day["stake"] <= 0).sum()),
        "最長の買い目なしの日数": float(_streak((per_day["stake"] <= 0).to_numpy())),
        "的中レース": float((per_race["paid"] > 0).sum()),
        "レースの的中率": float((per_race["paid"] > 0).mean()) if len(per_race) else float("nan"),
        "買い目の的中率": len(hit_rows) / max(len(bought), 1) if len(bought) else float("nan"),
        "平均点数": float(per_race["points"].mean()) if len(per_race) else float("nan"),
        "的中の払戻の平均": float(hit_rows["payout"].mean()) if len(hit_rows) else float("nan"),
        "的中の払戻の中央": float(hit_rows["payout"].median()) if len(hit_rows) else float("nan"),
        "最大連敗": float(_streak((per_race["paid"] <= 0).to_numpy())),
        "最長の的中なしの日数": float(_streak((active_days["hits"] <= 0).to_numpy())),
        "購入額": stake,
        "払戻額": paid,
        "純利益": paid - stake,
        "回収率": paid / stake if stake else float("nan"),
        "1レースの利益": (paid - stake) / max(len(per_race), 1),
        "1日の利益": (paid - stake) / max(len(days_all), 1),
        "最大の落ち込み": drawdown,
        "黒字の日の割合": float((active_days["paid"] > active_days["stake"]).mean()) if len(active_days) else float("nan"),
        "黒字の月の割合": float((active_months["paid"] > active_months["stake"]).mean()) if len(active_months) else float("nan"),
        "返還の点数": float(settled["refunded"].sum()),
    }
    for top in (1, 5, 10):
        out[f"払戻の上位{top}件を除いた回収率"] = without_top(bought, top)
    return out


def without_top(bought: pd.DataFrame, top: int) -> float:
    """払戻額の大きい ``top`` 件の払戻だけを 0 にした回収率（買った額はそのまま）。"""
    stake = float(bought["stake"].sum())
    if not stake:
        return float("nan")
    paid = np.sort(bought["paid"].to_numpy())
    return float(paid[:-top].sum() / stake) if len(paid) > top else 0.0


def by(settled: pd.DataFrame, key: pd.Series | str, minimum: int = 0) -> pd.DataFrame:
    """切り口（年・四半期・月・競馬場・券種・人気 など）ごとの、点数・的中・回収率。``key`` は列の名前か、買い目の表と同じ並びの値。"""
    bought = settled[settled["stake"] > 0]
    values = bought[key] if isinstance(key, str) else key.reindex(bought.index)
    grouped = bought.groupby(values, observed=True)
    out = grouped.agg(点数=("stake", "size"), レース=("race_id", "nunique"), 的中=("paid", lambda v: int((v > 0).sum())), 購入額=("stake", "sum"), 払戻額=("paid", "sum"))
    out["的中率"] = out["的中"] / out["点数"]
    out["回収率"] = out["払戻額"] / out["購入額"]
    return out[out["点数"] >= minimum]


def day_frame(settled: pd.DataFrame, universe: Universe) -> pd.DataFrame:
    """開催日ごとの買った額と払戻（買わない日は 0）。再抽出（ブートストラップ）のもと。"""
    bought = settled[settled["stake"] > 0]
    dates = bought["race_id"].map(universe.races.set_index("race_id")["race_date"])
    frame = bought.groupby(dates).agg(stake=("stake", "sum"), paid=("paid", "sum"))
    return frame.reindex(universe.days()).fillna(0.0)


def interval(days: pd.DataFrame, rounds: int = 3000, seed: int = 1227) -> tuple[float, float]:
    """回収率の 95% の幅（開催日ごとに再抽出）。"""
    stake, paid = days["stake"].to_numpy(), days["paid"].to_numpy()
    if stake.sum() <= 0:
        return float("nan"), float("nan")
    draws = np.random.default_rng(seed).integers(0, len(stake), size=(rounds, len(stake)))
    total = stake[draws].sum(axis=1)
    back = np.divide(paid[draws].sum(axis=1), total, out=np.full(rounds, np.nan), where=total > 0)
    return float(np.nanquantile(back, 0.025)), float(np.nanquantile(back, 0.975))


def difference_interval(days_a: pd.DataFrame, days_b: pd.DataFrame, rounds: int = 3000, seed: int = 1227) -> tuple[float, float, float]:
    """2つの買い方の回収率の差（a − b）と、その 95% の幅。同じ開催日をそろえて再抽出する。"""
    index = days_a.index.union(days_b.index)
    a, b = days_a.reindex(index).fillna(0.0), days_b.reindex(index).fillna(0.0)
    draws = np.random.default_rng(seed).integers(0, len(index), size=(rounds, len(index)))

    def back(frame: pd.DataFrame) -> np.ndarray:
        stake, paid = frame["stake"].to_numpy()[draws].sum(axis=1), frame["paid"].to_numpy()[draws].sum(axis=1)
        return np.divide(paid, stake, out=np.full(rounds, np.nan), where=stake > 0)

    diff = back(a) - back(b)
    point = a["paid"].sum() / max(a["stake"].sum(), 1e-9) - b["paid"].sum() / max(b["stake"].sum(), 1e-9)
    return float(point), float(np.nanquantile(diff, 0.025)), float(np.nanquantile(diff, 0.975))
