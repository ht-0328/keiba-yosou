"""中央と地方の全レースをつなげ、同じ物差しの能力の数字を、日付の順に更新しながら作る。

    python c02_ratings.py            # 研究の期間（2026-04-01 より前）
    python c02_ratings.py 最後        # 最後の評価のとき（evaluate_final.py が呼ぶ）

- 馬の番号（血統登録番号）は中央と地方で同じ。中央から地方へ移った馬と、交流競走で一緒に走った馬が、2つの世界の物差しをつなぐ。
- 着差の能力 r_time: そのレースの水準（出走馬のそれまでの能力の平均）に、勝ち馬との差（1,600m あたりの秒）を足したものを「その日の走り」とし、能力を少しずつ寄せる。
- 市場の能力 r_mkt: 着差の代わりに、確定の単勝から見た勝つ確率の対数を使う（過去のレースの分だけなので、買う時刻に使える）。
- ダートと芝は別の数字にする。どの値も「そのレースの前まで」の分（pre_*）と「その日の走り」（perf_*。次の走から使う）を分けて残す。
出力は graded/data/history[-最後].parquet（1行 = 1頭の出走）。
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import g_common as g
from g_common import base, common

COLUMNS = ["race_id", "race_date", "venue_code", "race_no", "race_name", "surface", "distance_m", "condition_code", "grade_code", "class_order", "class_name", "frame_no", "horse_no", "horse_id", "sex", "age",
           "jockey_code", "trainer_code", "carried", "body_weight", "weight_change", "win_odds", "abnormal", "ran", "finish", "time_diff", "corner4", "first_corner_rank", "last3f_rank", "affiliation", "trainer_area",
           "weight_type", "apprentice", "sire"]
CAP_SLOW = 4.0            # これより大きい着差は同じとみなす（1,600m あたりの秒）
CAP_STEP = 2.5            # 1走で動かす幅の上限
MARKET_SCALE = 1.3        # 勝つ確率の対数を、能力の単位（秒）に直す割り算
FLOOR_K = 0.18            # 走った数が増えても残す、1走の重み
PRIOR = {("J", 1): 0.0, ("N", 1): -2.5, ("J", 0): 0.0, ("N", 0): -2.5}


def load(end: str) -> pd.DataFrame:
    parts = []
    for side, path in (("J", g.JRA_FACTS), ("N", common.FACTS)):
        part = pd.read_parquet(path, columns=COLUMNS, filters=[("race_date", "<", end)])
        parts.append(part[(part["abnormal"] != "1") & (part["surface"] != "障害")].assign(side=side))
    table = pd.concat(parts, ignore_index=True)
    table["ran"] = table["ran"].astype(bool)
    return table.sort_values(["race_date", "race_id", "horse_no"], kind="stable").reset_index(drop=True)


def engine(table: pd.DataFrame, signal: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """日付の順に能力を更新する。返すのは、前までの能力・前までの走数・その日の走り・レースの水準。"""
    horse, _ = pd.factorize(table["horse_id"])
    race = pd.factorize(table["race_id"])[0]
    starts = np.flatnonzero(np.append(True, race[1:] != race[:-1]))
    ends = np.append(starts[1:], len(race))
    prior = np.array([PRIOR[(side, 1)] for side in table["side"].to_numpy()[starts]])
    rating, runs = np.full(horse.max() + 1, np.nan), np.zeros(horse.max() + 1)
    before, count, perf, level = (np.full(len(table), np.nan) for _ in range(4))
    for at, (first, last) in enumerate(zip(starts, ends)):
        who, s = horse[first:last], signal[first:last]
        r, n = rating[who], runs[who]
        before[first:last], count[first:last] = r, n
        ok = np.isfinite(s)
        if ok.sum() < 3:
            continue
        known = np.where(np.isfinite(r), r, prior[at])
        weight = np.where(np.isfinite(r), n / (n + 2.0), 0.0) + 0.03
        base_level = float(np.sum(weight[ok] * (known[ok] - s[ok])) / np.sum(weight[ok]))
        today = base_level + s
        perf[first:last], level[first:last] = today, base_level
        k = np.maximum(FLOOR_K, 1.0 / (n + 1.3))
        moved = known + k * np.clip(today - known, -CAP_STEP, CAP_STEP)
        rating[who[ok]] = np.where(np.isfinite(r), moved, today)[ok]
        runs[who[ok]] += 1
    return before, count, perf, level


def signals(table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    margin = -(table["time_diff"].clip(lower=0) * 1600 / table["distance_m"]).clip(upper=CAP_SLOW)
    time = margin.where(table["ran"] & table["finish"].notna()).to_numpy(dtype=float)
    inverse = (1.0 / table["win_odds"]).where(table["win_odds"] > 0)
    share = inverse / inverse.groupby(table["race_id"]).transform("sum")
    return time, (np.log(share) / MARKET_SCALE).to_numpy(dtype=float)


def rate(table: pd.DataFrame) -> pd.DataFrame:
    """日付の順に並んだ出走の表に、能力の数字の列を足す。"""
    table = table.reset_index(drop=True)
    for name in ("pre_time", "runs_time", "perf_time", "level_time", "pre_mkt", "runs_mkt", "perf_mkt", "level_mkt"):
        table[name] = np.nan
    for surface in ("ダート", "芝"):
        mask = (table["surface"] == surface).to_numpy()
        part = table[mask]
        for kind, signal in zip(("time", "mkt"), signals(part)):
            for name, values in zip(("pre", "runs", "perf", "level"), engine(part, signal)):
                table.loc[mask, f"{name}_{kind}"] = values
    return table


def main() -> None:
    common.lower_priority()
    final = len(sys.argv) > 1 and sys.argv[1] == "最後"
    table = rate(load(base.PERIODS[base.GRADED]["最後"][1] if final else g.RESEARCH_END))
    g.DATA.mkdir(parents=True, exist_ok=True)
    table.to_parquet(g.DATA / f"history{'-最後' if final else ''}.parquet", index=False)
    dirt = table[table["surface"] == "ダート"]
    print(f"{len(table):,} 行・{table['race_id'].nunique():,} レース・{table['race_date'].max()}")
    print(dirt[dirt["race_date"] >= "2019"].groupby(["side", "class_order", "class_name"])[["level_time", "level_mkt"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
