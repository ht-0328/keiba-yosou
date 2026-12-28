"""ばんえいの「道」の良し悪し: 隣どうしがそろって来るなら、その日の前のレースで来た道は、次のレースでも来やすいか。

    uv run python "research/地方の4対象の予想/analysis/pools/c10_lanes.py"

- 道（馬番）ごとの出来: 前のレースの「3着以内に来たか − 市場から見た3着以内の確率」を、馬番の差で重みを付けて（幅 WIDTH）平均したもの。同じ日の前のレース・前の開催日の全レースの2つ。
  当日の分は、発走の MINUTES 分前までに発走時刻から RESULT 分たったレースだけ使う（結果が出ているもの）。
- 確かめ: 勝ち馬の条件付きロジットで、市場の確率（確定オッズ。長い期間で見るため。参考）と、買う時刻の市場（c05 の p_market）のそれぞれに足して、係数と標準誤差を見る。
- 隣どうしの上乗せが、馬場状態・頭数で変わるかも数える（2着の段の条件付きロジットを、条件ごとに）。
南関東でも同じことを数えて、ばんえいだけの話かを確かめる。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pool_paths  # noqa: E402
import base  # noqa: E402
import c01_order_fit as order_fit  # noqa: E402
import common  # noqa: E402
import pool_features as features  # noqa: E402
import pool_market  # noqa: E402
import pool_order  # noqa: E402
import pools  # noqa: E402

WIDTH, MINUTES, RESULT, SHRINK = 1.0, 14, 10, 10.0


def frame_of(target: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    races = pd.read_parquet(base.DATA / "races.parquet", columns=["race_id", "date", "target", "venue", "post_time", "going_dirt", "weather"])
    races = races[(races["target"] == target) & (races["date"] < base.FINAL_FROM) & races["post_time"].fillna("").str.fullmatch(r"\d{4}")]
    races["post"] = races["post_time"].str[:2].astype(int) * 60 + races["post_time"].str[2:].astype(int)
    entries = pd.read_parquet(base.DATA / "entries.parquet", columns=["race_id", "horse_no", "finish", "final_win"])
    entries = entries[(entries["final_win"] > 0) & (entries["finish"] > 0) & (entries["horse_no"] <= 18)].merge(races, on="race_id")
    return races, entries.sort_values(["venue", "date", "post", "race_id", "horse_no"]).reset_index(drop=True)


def surprise(entries: pd.DataFrame, target: str) -> np.ndarray:
    """3着以内に来たか − 市場から見た確率。"""
    ids, race = np.unique(entries["race_id"], return_inverse=True)
    odds = np.full((len(ids), features.HORSES), np.nan)
    odds[race, entries["horse_no"] - 1] = entries["final_win"]
    strength = pools.shares(odds)
    paid = np.full(len(ids), 3)
    place = np.concatenate([features.market("複勝", strength[at:at + 300], np.zeros((1, 18), dtype=int), paid[at:at + 300], pool_order.powers()[target]) for at in range(0, len(ids), 300)])
    return (entries["finish"] <= 3).to_numpy(float) - place[race, entries["horse_no"] - 1]


def lane_scores(entries: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """馬ごとの、当日の前のレースの道の出来と、前の開催日の道の出来。"""
    today, before = np.zeros(len(entries)), np.zeros(len(entries))
    lane, post, gap = entries["horse_no"].to_numpy(float), entries["post"].to_numpy(), entries["surprise"].to_numpy()
    last: dict[str, np.ndarray] = {}
    for (venue, _), rows in entries.groupby(["venue", "date"], sort=True).indices.items():
        kernel = np.exp(-0.5 * ((lane[rows][:, None] - lane[rows][None, :]) / WIDTH) ** 2)
        seen = post[rows][None, :] + RESULT <= post[rows][:, None] - MINUTES
        weight = kernel * seen
        today[rows] = (weight @ gap[rows]) / (weight.sum(axis=1) + SHRINK)
        if venue in last:
            old = last[venue]
            weight = np.exp(-0.5 * ((lane[rows][:, None] - lane[old][None, :]) / WIDTH) ** 2)
            before[rows] = (weight @ gap[old]) / (weight.sum(axis=1) + SHRINK)
        last[venue] = rows
    return today, before


def logit(entries: pd.DataFrame, columns: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, float, int]:
    """勝ち馬の条件付きロジット。係数・標準誤差・1レースあたりの対数尤度・レース数。"""
    race = np.unique(entries["race_id"], return_inverse=True)[1]
    won = (entries["finish"] == 1).to_numpy(float)
    single = np.bincount(race, weights=won) == 1
    keep = single[race]
    race, won, x = np.unique(race[keep], return_inverse=True)[1], won[keep], np.column_stack(columns)[keep]
    beta, count = np.zeros(x.shape[1]), race.max() + 1
    for _ in range(12):
        value = x @ beta
        top = np.full(count, -np.inf)
        np.maximum.at(top, race, value)
        p = np.exp(value - top[race])
        p /= np.bincount(race, weights=p)[race]
        mean = np.stack([np.bincount(race, weights=p * column) for column in x.T], axis=1)
        bend = (x * p[:, None]).T @ x - mean.T @ mean
        beta = beta + np.linalg.solve(bend, x.T @ (won - p))
    return beta, np.sqrt(np.diag(np.linalg.inv(bend))), float(np.log(p[won == 1]).mean()), count


def neighbor_by_condition(target: str, races: pd.DataFrame, entries: pd.DataFrame) -> list[list[object]]:
    """2着の段の、馬番の差1の上乗せを、条件ごとに。"""
    out = []
    keys = {"馬場状態": races.set_index("race_id")["going_dirt"], "年": races.set_index("race_id")["date"].str[:4], "月": races.set_index("race_id")["date"].str[5:7]}
    table = entries.assign(frame=1)
    for name, values in keys.items():
        group = table["race_id"].map(values)
        for value in sorted(group.unique()):
            logs, places = order_fit.stage_rows(order_fit.races_of(table[group == value]))
            if len(logs) >= 300:
                beta, error = order_fit.fit_stage(logs, places, 1, True)
                out.append([target, name, value, len(logs), f"{beta[1]:+.3f}±{error[1]:.3f}", f"{beta[2]:+.3f}±{error[2]:.3f}"])
    return out


def main() -> None:
    common.lower_priority()
    rows, conditions = [], []
    for target in (base.BANEI, base.SOUTH):
        races, entries = frame_of(target)
        entries["surprise"] = surprise(entries, target)
        entries["today"], entries["before"] = lane_scores(entries)
        entries["period"] = [base.period_of(target, date) for date in entries["date"]]
        market = pool_market.table(target, 14) if pool_market.path(target, 14).exists() else None
        for period in ("前", "作る", "選ぶ"):
            part = entries[entries["period"] == period]
            start = np.log(1.0 / part["final_win"].to_numpy())
            beta, error, value, count = logit(part, [start, part["today"], part["before"]])
            plain = logit(part, [start])[2]
            rows.append([target, period, "確定の単勝（参考）", count, f"{beta[1]:+.2f}±{error[1]:.2f}", f"{beta[2]:+.2f}±{error[2]:.2f}", f"{value - plain:+.5f}"])
            if market is not None:
                live = part.merge(market, on=["race_id", "horse_no"])
                if len(live):
                    beta, error, value, count = logit(live, [np.log(live["p_market"]), live["today"], live["before"]])
                    plain = logit(live, [np.log(live["p_market"])])[2]
                    rows.append([target, period, "14分前の市場", count, f"{beta[1]:+.2f}±{error[1]:.2f}", f"{beta[2]:+.2f}±{error[2]:.2f}", f"{value - plain:+.5f}"])
        entries[["race_id", "horse_no", "today", "before"]].to_parquet(pool_paths.DATA / f"lanes-{target}.parquet", index=False)
        conditions += neighbor_by_condition(target, races, entries[entries["period"] != "選ぶ"])
    text = ["# 道（馬番）の良し悪し", "", "## 当日の前のレース・前の開催日の、道の出来を市場に足したとき（勝ち馬の条件付きロジット）", "",
            common.table(["対象", "期間", "出発点", "レース", "当日の道の係数", "前の開催日の道の係数", "対数尤度の差"], rows), "", "## 隣どうしの上乗せ（2着の段。log）を条件ごとに（選ぶ期間は入れない）", "",
            common.table(["対象", "条件", "値", "レース", "馬番の差1", "馬番の差2"], conditions)]
    (pool_paths.REPORT / "道の良し悪し.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


if __name__ == "__main__":
    main()
