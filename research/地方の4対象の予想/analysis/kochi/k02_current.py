"""今の本番の方式（2026-11-22 に入れた形）を、その年より前のレースだけで学ぶ形で再現する。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/kochi/k02_current.py" fit            # 年ごとに学んで保存する（長い）
    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/kochi/k02_current.py" 14 12 10 8     # 保存したモデルで、買う時刻ごとに当てる

材料・学ぶ範囲（高知 1300〜1600m・9頭以上）・モデル（LightGBM 5本と CatBoost の平均）・線は本番のまま。違うのは、年ごとに学び直すことだけ。
出力は data/current-K<K>.parquet（race_id・horse_no・win_probability・top3_probability・value ほか）。
"""

from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import here  # noqa: E402
import common  # noqa: E402
import market  # noqa: E402
import pandas as pd  # noqa: E402

from 高知ファイナルの買い目 import final_models  # noqa: E402
from 高知ファイナルの買い目.final_columns import FEATURES, MARKET, MARKET_SHARE  # noqa: E402

final_models.CAT_PARAMS["thread_count"] = here.THREADS
final_models.PARAMS["num_threads"] = here.THREADS
KEEP = ["race_id", "horse_no", "source", "odds", "place_low", "pop_now", MARKET_SHARE, "field_size", "distance_m", "win_probability", "top3_probability", "value"]
MODELS = here.DATA / "current-models"
NEEDED = ["race_id", "race_date", "horse_no", "finish", "win", "top3", "win_odds", "ran", "is_target", *[name for name in FEATURES if name not in MARKET]]


def fit(table: pd.DataFrame) -> None:
    MODELS.mkdir(exist_ok=True)
    started = time.perf_counter()
    marked = market.market_columns(table[(table["win_odds"] > 0) & table["ran"].astype(bool) & table["finish"].notna()], "win_odds")
    for year in range(2020, 2027):
        path = MODELS / f"{year}.pkl"
        if path.exists():
            continue
        past = marked[marked["race_date"] < f"{year}-01-01"]
        path.write_bytes(pickle.dumps(final_models.FinalModels.fit(past)))
        print(f"{year}: {len(past):,} 行で学んだ（{time.perf_counter() - started:.0f} 秒）", flush=True)


def score(table: pd.DataFrame, minutes: int) -> pd.DataFrame:
    rows, parts = market.finals(table, minutes), []
    for year, now in rows.groupby(rows["race_date"].str[:4]):
        models = pickle.loads((MODELS / f"{year}.pkl").read_bytes())
        parts.append(models.score(now.reset_index(drop=True))[KEEP])
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    common.lower_priority()
    table = pd.read_parquet(here.table_file(), columns=list(dict.fromkeys(NEEDED)))
    if sys.argv[1:] == ["fit"]:
        fit(table)
        return
    for minutes in map(int, sys.argv[1:]):
        score(table, minutes).to_parquet(here.DATA / f"current-K{minutes}.parquet", index=False)


if __name__ == "__main__":
    main()
