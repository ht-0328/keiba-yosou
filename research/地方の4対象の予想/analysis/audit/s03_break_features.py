"""南関東のこわす試験2: ある日以後の着順・時計・通過順・人気・確定オッズを全部でたらめにして材料の表を作り直しても、その日までの南関東の行の材料が変わらないか。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/s03_break_features.py" 2025-10-01

- 最後の評価の期間の行は、読んだらすぐ捨てる。捨てても変わらないこと（未来の行に頼っていないこと）も、同じ比べで確かめたことになる。
- こわした日そのものの行では、当日の傾向（f_today_*。前のレースの結果を使う）だけは変わってよい。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import south_replay as replay  # noqa: E402
import a01_features  # noqa: E402
import board  # noqa: E402
import broken  # noqa: E402
import chosen  # noqa: E402
import common  # noqa: E402
import forecast  # noqa: E402
import frame_value  # noqa: E402
import money  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pipeline  # noqa: E402

RESULTS = ["finish", "finish_time", "time_diff", "corner4", "last3f", "first_corner_rank", "last3f_rank", "popularity", "win_odds", "win_payout", "place_payout"]


def spoiled(read, day: str):
    def reader(path, *args, **kwargs):
        table = read(path, *args, **kwargs)
        table = table[table["race_date"].astype(str) < replay.base.FINAL_FROM].reset_index(drop=True)
        rows = (table["race_date"].astype(str) >= day) & table["ran"].astype(bool) & (table["win_odds"] > 0)
        return broken.shuffled(table, RESULTS, rows.to_numpy())
    return reader


def main() -> None:
    common.lower_priority()
    day, kept = sys.argv[1], pd.read_parquet
    a01_features.pd.read_parquet = spoiled(kept, day)
    try:
        made = a01_features.build()
    finally:
        a01_features.pd.read_parquet = kept
    names = [name for name in made if name.startswith("f_")]
    keys, year = ["race_id", "horse_no"], int(day[:4])
    made = made.loc[made["venue"].isin(replay.setup.VENUES) & (made["year"] >= year - 1), [*keys, "race_date", *names]]
    saved = kept(common.FEATURES, columns=[*keys, *names], filters=[("year", ">=", year - 1), ("race_date", "<", replay.base.FINAL_FROM)])
    both = made.merge(saved, on=keys, suffixes=("", "_y"))
    date = both["race_date"].astype(str).str[:10]
    for title, rows in ((f"{day} より前", date < day), (f"{day} の当日", date == day), (f"{day} より後", date > day)):
        some, wrong = both[rows], []
        for name in names:
            left, right = some[name].to_numpy(float), some[f"{name}_y"].to_numpy(float)
            gap = np.abs(left - right)
            bad = (np.isnan(left) != np.isnan(right)) | (np.nan_to_num(gap) > 1e-4 * np.maximum(1.0, np.abs(np.nan_to_num(right))))
            if bad.any():
                wrong.append((name, int(bad.sum()), float(np.nanmax(gap))))
        wrong.sort(key=lambda item: -item[1])
        others = [name for name, *_ in wrong if not any(word in name for word in ("fig", "strength", "today"))]
        print(f"{title}: 指数（fig・strength）と当日の傾向（today）のほかで変わったもの {len(others)} {others[:8]}")
        print(f"{title}: {len(some):,} 頭・材料 {len(names)} 個のうち変わったもの {len(wrong)}: " + "・".join(f"{name} {count:,}頭（最大 {most:.2g}）" for name, count, most in wrong[:12]), flush=True)
    effect(made, day)


def effect(made: pd.DataFrame, day: str) -> None:
    """作り直した材料（こわした日より前の行）を先生に当て直すと、買い目がどれだけ変わるか。先生と能力の予想は保存分のまま。"""
    kept, offset = pd.read_parquet, 14
    fresh = made[made["race_date"].astype(str) < day].set_index(["race_id", "horse_no"])

    def reader(path, *args, **kwargs):
        table = kept(path, *args, **kwargs)
        if Path(path) != common.FEATURES or "f_fig_mean3" not in table:
            return table
        names = [name for name in table if name.startswith("f_") and name in fresh]
        found = fresh[names].reindex(pd.MultiIndex.from_frame(table[["race_id", "horse_no"]]))
        use = found.index.isin(fresh.index)
        table.loc[use, names] = found[names].to_numpy()[use]
        return table

    forecast.pd.read_parquet = reader
    try:
        raw = forecast.predict(offset)
    finally:
        forecast.pd.read_parquet = kept
    old = kept(replay.setup.DATA / f"raw-K{offset}.parquet")
    names = [name for name in raw if name.startswith(("all-", "south-"))]
    gap = np.abs(raw[names].mean(axis=1) - old[names].mean(axis=1))
    board.pd.read_parquet = lambda path, *args, **kwargs: raw if Path(path).name == f"raw-K{offset}.parquet" else kept(path, *args, **kwargs)
    try:
        horses = board.build(offset, form=chosen.FORM)
    finally:
        board.pd.read_parquet = kept
    frames = frame_value.table(horses, offset, "作る＋選ぶ", pipeline.weights(offset, horses))
    bets, saved = replay.bets(horses, pipeline.joined(replay.single_priced(horses, offset), frames)), replay.saved(offset)
    done = [money.settle(some[some["race_id"].str[:8] < day.replace("-", "")], money.Book.read()) for some in (saved, bets)]
    print(f"その材料で買い直す（{day} より前）: ずれの差 平均 {gap[gap > 0].mean():.4f}・最大 {gap.max():.3f}・買い目の変わるレース {len(replay.differ(bets, saved, day.replace('-', '')))} / {done[0]['race_id'].nunique():,}・回収率 保存分 {done[0]['paid'].sum() / done[0]['stake'].sum():.1%} → {done[1]['paid'].sum() / done[1]['stake'].sum():.1%}", flush=True)


if __name__ == "__main__":
    main()
