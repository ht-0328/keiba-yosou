"""ばんえいのこわす試験2: あるレースの発走 30 分前より後に発走した全部のレースの結果をでたらめにして材料を作り直しても、そのレースの材料 199 個が変わらないか。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/m02_break_day.py" 2024-08-10:7 2025-11-15:9 …    （日付:レース番号）

こわす列: 着順・時計・単勝オッズ・人気（走った馬どうしで、レースの中で入れ替える）。日付を省いた比べとして、こわしたあとの別の日のレースで材料がどれだけ変わるかも出す（こわし方が効いているかの確かめ）。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import banei_replay as replay  # noqa: E402
import broken  # noqa: E402
import features  # noqa: E402
import n03_features  # noqa: E402
import n04_ability  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS = ["finish", "time", "win_odds", "pop"]


def minutes(post: pd.Series) -> pd.Series:
    return post.str[:2].astype(int) * 60 + post.str[2:].astype(int)


def spoiled(runs: pd.DataFrame, day: str, race_no: int) -> pd.DataFrame:
    at = minutes(runs["post"])
    start = int(at[(runs["date"] == day) & (runs["race_no"] == race_no)].iloc[0])
    later = (runs["date"] > day) | ((runs["date"] == day) & (at > start - features.SEEN_AFTER))
    ran = (runs["abnormal"] == 0) & runs["finish"].gt(0)
    return broken.shuffled(runs.rename(columns={"rid": "race_id"}), RESULTS, (later & ran).to_numpy()).rename(columns={"race_id": "rid"})


def gaps(then: pd.DataFrame, now: pd.DataFrame, races: set[str], names: list[str]) -> tuple[int, dict[str, int]]:
    """（レースの頭数, 値の違う材料 → 馬の数）。"""
    left, right = [table[table["race_id"].isin(races)].set_index(["race_id", "horse_no"])[names].sort_index() for table in (then, now)]
    if not left.index.equals(right.index):
        return len(left), {"馬の顔ぶれ": len(left.index.symmetric_difference(right.index))}
    same = np.isclose(left.to_numpy(), right.to_numpy(), rtol=1e-5, atol=1e-6, equal_nan=True)
    return len(left), {name: int(count) for name, count in zip(names, (~same).sum(axis=0)) if count}


def main() -> None:
    runs, now = replay.runs.confirmed(), pd.read_parquet(replay.runs.DATA / "features.parquet")
    _, names = n04_ability.load()
    seen = replay.runs.visible("作る＋選ぶ", 14)
    present = pd.Series(pd.MultiIndex.from_frame(runs[["rid", "umaban"]].astype({"umaban": int})).isin(pd.MultiIndex.from_frame(seen[["race_id", "horse_no"]].astype({"horse_no": int}))), index=runs.index)
    for value in sys.argv[1:]:
        day, race_no = value.split(":")
        then, _ = n03_features.features.build(spoiled(runs, day, int(race_no)), present)
        mine = now[(now["date"] == day) & (now["race_no"] == int(race_no))]
        before, after = now[(now["date"] < day) & (now["date"] >= "2023-01-01")], now[now["date"] > day]
        count, found = gaps(then, now, set(mine["race_id"]), names)
        print(f"{day} {race_no}R: {count} 頭・材料 {len(names)} 個・違い {found or 'なし'}・前の日までのレースの違い {gaps(then, now, set(before['race_id']), names)[1] or 'なし'}・後の日のレースで変わった材料 {len(gaps(then, now, set(after['race_id']), names)[1])} 個", flush=True)


if __name__ == "__main__":
    main()
