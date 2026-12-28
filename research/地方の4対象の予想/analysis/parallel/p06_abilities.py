"""オッズを使わない能力の予想（前の研究の a03_ability.py）を、新しい日のレースにも付ける。

- 年 Y のレースは、Y より前の年のレースだけで学んだモデルで当てる（決めた方式と同じ）。年ごとのモデルは1回だけ学んで 作業/前の研究/data/models/<年>/ に残し、次からは使い回す。
- 2026 年のモデルは、もとの材料の表（features-学び.parquet）で学ぶ。もとの予想と同じ値になるかを、2026 年 1〜3 月のレースで確かめてから使う（違いすぎたら止まる）。
- もとの予想の表のうち、記録の初日より前の行は変えない。新しい日の行だけを足す。

    p06_abilities.py --learn 2026 [lgb_win …]   # その年のモデルだけを先に学ぶ（材料の表の新しい日を待たずに始められる。時間がかかるのはここ）
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import places
import a03_ability as ability
import common
import lightgbm as lgb
import numpy as np
import pandas as pd

FAMILIES = ("lgb_win", "lgb_top3", "lgb_top2", "lgb_rank")
#: 学び直したモデルと、もとの予想の、順位の相関の下限（計算の並び順による小さな違いだけを許す）。
CLOSE = 0.995
KEYS = ["race_id", "horse_no"]


def model_path(year: int, family: str) -> Path:
    return common.DATA / "models" / str(year) / f"{family}.txt"


def table_for(year: int) -> tuple[pd.DataFrame, list[str]]:
    """``year`` のモデルを学ぶ表。2026 年は、もとの材料の表。"""
    current = common.FEATURES
    common.FEATURES = common.DATA / "features-学び.parquet" if year == 2026 else current
    try:
        return ability.load()
    finally:
        common.FEATURES = current


def learn(year: int, families: list[str]) -> None:
    table, features = table_for(year)
    ran = table[table["ran"]]
    train, first = ran[ran["year"] < year], int((ran["year"] <= ability.PILOT_TRAIN_UNTIL).sum())
    trees = json.loads(ability.TREES_FILE.read_text(encoding="utf-8"))
    for family in families:
        started = time.perf_counter()
        count = int(round(trees[family] * (len(train) / first) ** 0.5))
        model = ability.lgb_fit(family, train, features, count)
        if year == 2026:
            same_as_before(family, model, table, features)
        path = model_path(year, family)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(model.model_to_string(), encoding="utf-8", newline="\n")
        print(f"{family} {year}: 学ぶ {len(train):,} 行・木 {count} 本（{time.perf_counter() - started:.0f} 秒）", flush=True)


def same_as_before(family: str, model: lgb.Booster, table: pd.DataFrame, features: list[str]) -> None:
    old = pd.read_parquet(places.ORIGINAL_OLD / "data" / f"ability-{family}.parquet")
    part = table[(table["race_date"].astype(str) >= "2026-01-01") & (table["race_date"].astype(str) < places.base.FINAL_FROM)]
    pair = part[KEYS].assign(new=model.predict(part[features])).merge(old, on=KEYS)
    found = float(pair["new"].corr(pair["score"], method="spearman"))
    print(f"{family}: もとの予想との順位の相関 {found:.4f}・差の最大 {(pair['new'] - pair['score']).abs().max():.4f}", flush=True)
    if not found >= CLOSE:
        raise SystemExit(f"{family}: 学び直したモデルが、もとの予想と違いすぎます")


def with_new_days(old: pd.DataFrame, new: pd.DataFrame, first: str) -> pd.DataFrame:
    """もとの表の ``first`` より前の行に、新しい日の行を足す。"""
    day = first.replace("-", "")
    return pd.concat([old[old["race_id"].str[:8] < day], new[new["race_id"].str[:8] >= day]], ignore_index=True)


def new_rows(family: str, rows: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for year, part in rows.groupby("year"):
        model = lgb.Booster(model_str=model_path(int(year), family).read_text(encoding="utf-8"))
        parts.append(part[KEYS].assign(score=model.predict(part[model.feature_name()])))
    return pd.concat(parts, ignore_index=True)


def learn_only(words: list[str]) -> None:
    year = int(words[words.index("--learn") + 1])
    wanted = [family for family in FAMILIES if family in words] or list(FAMILIES)
    learn(year, [family for family in wanted if not model_path(year, family).exists()])


def main() -> None:
    end = places.must_be_parallel()
    common.lower_priority()
    if "--learn" in sys.argv:
        return learn_only(sys.argv[1:])
    rows = pd.read_parquet(common.FEATURES, filters=[("race_date", ">=", places.START), ("race_date", "<", end)])
    if rows.empty:
        raise SystemExit(f"材料の表に {places.START} から {end} の前日までのレースがありません")
    for year in sorted(rows["year"].unique()):
        wanted = [family for family in FAMILIES if not model_path(int(year), family).exists()]
        if wanted:
            learn(int(year), wanted)
    for family in FAMILIES:
        path = common.DATA / f"ability-{family}.parquet"
        out = with_new_days(pd.read_parquet(path), new_rows(family, rows).astype({"score": np.float64}), places.START)
        out.to_parquet(path, index=False)
    print(f"能力の予想を足した馬: {len(rows):,}")


if __name__ == "__main__":
    sys.exit(main())
