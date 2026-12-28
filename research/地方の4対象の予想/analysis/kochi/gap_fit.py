"""決めた方式の予想の「売れ方からのずれ」の大きさを直したり、買う時刻の枠連・馬連・複勝を足したりすると、当たり具合が良くなるかを数える部品。

点数 = 単勝の売れ方の対数 × a ＋ ずれ × b ＋ ほかの券種の売れ方の、単勝とのずれ × c。a・b・c は、確かめる日より前のファイナルだけで学ぶ（半年ごとに学び直す）。
当たり具合 = 実際に来た馬に付けていた確率の対数の、レースごとの差（直したもの − 今の予想）。0 より大きいほど良くなっている。
"""

from __future__ import annotations

import a21_softmax
import crowd
import here  # noqa: F401
import numpy as np
import pandas as pd
import seen_periods
import stage_model
from scipy.optimize import minimize

#: 学び直す日（ここより前だけで学び、次の日付までを確かめる）。
CUTS = ("2021-01-01", "2022-01-01", "2023-01-01", "2024-01-01", "2024-07-01", "2025-01-01", "2025-07-01", "2026-01-01", "2026-04-01", "2026-07-01", "2026-10-01", "2099-01-01")
GAP = "ずれ"
EXTRA = {"枠連": "bracket", "馬連": "quinella", "複勝": "place"}
#: 学び方の名前 → 使う列。「固定」は学ばず、ずれに決まった倍率を掛けるだけ。
LEARNED = {"売れ方とずれの倍率を学ぶ": ("lm", GAP), "倍率＋枠連": ("lm", GAP, "枠連"), "倍率＋馬連": ("lm", GAP, "馬連"), "倍率＋枠連＋複勝": ("lm", GAP, "枠連", "複勝")}
FIXED = {"ずれを 1.2 倍（固定）": 1.2, "ずれを 1.4 倍（固定）": 1.4, "ずれを 1.6 倍（固定）": 1.6}


def centered(values: pd.Series, race: pd.Series) -> pd.Series:
    clean = values.replace([np.inf, -np.inf], np.nan).clip(-3, 3)
    return (clean - clean.groupby(race).transform("mean")).fillna(0.0)


def table(minutes: int) -> pd.DataFrame:
    """馬ごとの、売れ方の対数・予想のずれ（1着の段 gap1・2と3着の段 gap2）・ほかの券種の売れ方のずれ。"""
    rows = seen_periods.horses(minutes)
    rows = rows[rows["odds"].notna() & rows["s1"].notna()]
    out = rows[["race_id", "race_date", "horse_no", "finish", "period", "lm", "s1", "s2", "is_target"]].merge(crowd.table(minutes).drop(columns="period"), on=["race_id", "horse_no"], how="left")
    out["gap1"], out["gap2"] = centered(out["s1"] - out["lm"], out["race_id"]), centered(out["s2"] - out["lm"], out["race_id"])
    for name, column in EXTRA.items():
        out[name] = centered(np.log(out[column].clip(1e-5)) - np.log(out["share"].clip(1e-5)), out["race_id"])
    return out.sort_values(["race_date", "race_id", "horse_no"]).reset_index(drop=True)


def starts_of(rows: pd.DataFrame) -> np.ndarray:
    return a21_softmax.race_starts(rows["race_id"].astype(str) + "-" + rows["stage"].astype(str))


def solve(rows: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """重み。売れ方とずれは 1、足す列は 0 から離れすぎないように抑える。"""
    x, label, starts = rows[columns].to_numpy(float), rows["label"].to_numpy(), starts_of(rows)
    home, hold = np.array([1.0, 1.0] + [0.0] * (len(columns) - 2)), np.array([10.0, 10.0] + [20.0] * (len(columns) - 2))

    def loss(weight: np.ndarray) -> tuple[float, np.ndarray]:
        chance = a21_softmax.group_softmax(x @ weight, starts)
        away = weight - home
        return float(-np.log(np.clip(chance[label == 1], 1e-12, None)).sum() + 0.5 * (hold * away ** 2).sum()), x.T @ (chance - label) + hold * away

    return minimize(loss, home, jac=True, method="L-BFGS-B").x


def score(rows: pd.DataFrame, columns: list[str], weight: np.ndarray) -> np.ndarray:
    """来た馬に付けた確率の対数（段ごとに1つ）。"""
    chance = a21_softmax.group_softmax(rows[columns].to_numpy(float) @ weight, starts_of(rows))
    return np.log(np.clip(chance[rows["label"].to_numpy() == 1], 1e-12, None))


def gains(data: pd.DataFrame, name: str) -> tuple[pd.DataFrame, dict[str, list[float]]]:
    """レースごとの当たり具合の差（今の予想との差）と、最後に学んだ重み。"""
    stages = {"1着": ("gap1", stage_model.stage_rows(data, 1)), "2・3着": ("gap2", pd.concat([stage_model.stage_rows(data, 2), stage_model.stage_rows(data, 3)], ignore_index=True))}
    parts, last = [], {}
    for stage, (gap, rows) in stages.items():
        columns = [gap if column == GAP else column for column in LEARNED.get(name, ("lm", GAP))]
        for begin, end in zip(CUTS, CUTS[1:]):
            now = rows[(rows["race_date"] >= begin) & (rows["race_date"] < end)]
            if now.empty:
                continue
            weight = solve(rows[rows["race_date"] < begin], columns) if name in LEARNED else np.array([1.0, FIXED[name]])
            key = now[now["label"] == 1]
            parts.append(pd.DataFrame({"race_id": key["race_id"].to_numpy(), "period": key["period"].to_numpy(), "stage": stage, "gain": score(now, columns, weight) - score(now, ["lm", gap], np.ones(2))}))
            last[stage] = np.round(weight, 2).tolist()
    return pd.concat(parts, ignore_index=True), last


def told(found: pd.DataFrame, scopes: tuple[str, ...]) -> list[str]:
    """期間ごとの「1レースあたりの差（誤差の何倍か）」。"""
    out = []
    for scope in scopes:
        race = found[(found["period"] == scope) | (scope == "全部")].groupby("race_id")["gain"].sum()
        out.append(f"{race.mean():+.4f}（{race.mean() / race.sem():+.1f}）")
    return out
