"""入口 H45 の下ごしらえ: 2着専用・3着専用の読み違いのモデルを、2つの作り方で年ごとに学んで当てる。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h45_place_models.py          # 全部の年（約 40分）
    uv run python research/帯狙いの検証2027/cycles/h45_place_models.py 2025     # その年だけ

- 作り方 A（列の頭 a2・a3）: 着順そのものを当てる。全部の馬・「2着になる」「3着になる」が正解・出発点は確定の単勝の Harville の2着・3着の確率。
- 作り方 B（列の頭 b2・b3）: 段を当てる。上の着順の馬を除いた残りの馬・「残りの中でいちばん上に来る」が正解・出発点は、残りの馬でそろえ直した確定の単勝に、
  学習の年までで当てはめた段の指数を掛けたもの（割り引いた Harville）。
- 系統・学習の値・年の分け方は今の系統のモデル（H27）と同じ。どちらの作り方も、当てる行は全部の馬（材料だけから点数を出す）。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/cache/H45-着順専用のモデル/<年>.parquet``（列: race_id・date・no と <頭>_<系統>）・木の数と段の指数の ``<年>.json``
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import CACHE  # noqa: E402
from 帯狙いの検証2027.cycles.common_table import common_table  # noqa: E402
from 帯狙いの検証2027.cycles.conditional_logit import ConditionalLogit  # noqa: E402
from 帯狙いの検証2027.cycles.forward_weights import race_starts  # noqa: E402
from 帯狙いの検証2027.cycles.full_speed import full_speed  # noqa: E402
from 帯狙いの検証2027.cycles.h27_family_variants import YEARS  # noqa: E402
from 帯狙いの検証2027.cycles.harville_top3 import harville_places  # noqa: E402
from 帯狙いの検証2027.cycles.residual_trainer import ResidualTrainer, logit  # noqa: E402
from 帯狙いの検証2027.cycles.signal_families import FAMILIES, family_columns  # noqa: E402

FOLDER = "H45-着順専用のモデル"
#: 列の頭 → 当てる着順（a = 着順そのもの・b = 段）。
PLACES = {"a2": 2, "a3": 3, "b2": 2, "b3": 3}
_KEYS = ["race_id", "date", "no"]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    years = [int(value) for value in sys.argv[1:]] or list(YEARS)
    full_speed()
    horses, features, _ = common_table()
    folder = CACHE / FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    places = place_starts(horses)
    for test_year in years:
        if not (folder / f"{test_year}.parquet").exists():
            one_year(horses, features, places, test_year, folder)


def place_scores() -> pd.DataFrame:
    """年ごとの表をつないだ馬の単位の表（列: race_id・date・no と、``place_columns`` の列）。"""
    return pd.concat([pd.read_parquet(CACHE / FOLDER / f"{year}.parquet") for year in YEARS], ignore_index=True)


def place_columns(head: str) -> list[str]:
    """列の頭（a2・a3・b2・b3）の、系統ごとの列の名前。"""
    return [f"{head}_{family}" for family in FAMILIES]


def place_starts(horses: pd.DataFrame) -> dict[int, np.ndarray]:
    """着順（2・3）→ 馬ごとの、確定の単勝の Harville のその着順の確率（単勝の無い馬は NaN）。"""
    second, third = np.full(len(horses), np.nan), np.full(len(horses), np.nan)
    known = horses["q_final"].notna().to_numpy()
    for rows in horses[known].groupby("race_id", sort=False).indices.values():
        index = np.flatnonzero(known)[rows]
        second[index], third[index] = harville_places(horses["q_final"].to_numpy()[index])
    return {2: second, 3: third}


def stage_rows(horses: pd.DataFrame, place: int) -> np.ndarray:
    """``place`` 着の段に並ぶ馬（1〜3着が1頭ずつ決まったレースの、それより上の着順の馬を除いた残り。単勝のある馬だけ）。"""
    rank, usable = horses["rank"].to_numpy(dtype=float), horses["q_final"].notna().to_numpy()
    counts = pd.DataFrame({"race_id": horses["race_id"].to_numpy(), **{str(value): usable & (rank == value) for value in (1, 2, 3)}}).groupby("race_id").sum()
    clean = horses["race_id"].isin(counts.index[(counts == 1).all(axis=1)]).to_numpy()
    return usable & clean & ~(rank < place)


def stage_start(horses: pd.DataFrame, place: int, rows: np.ndarray, fit: np.ndarray) -> tuple[np.ndarray, float]:
    """（``place`` 着の段の出発点の確率, 段の指数）。``rows`` は ``stage_rows`` の選び方。確率 ∝ 残りの馬の確定の単勝^指数（レースで合計 1）。指数は ``fit`` の行（学習の年）で当てはめる。``rows`` の外は NaN。"""
    order = np.flatnonzero(rows)[np.argsort(horses["race_id"].to_numpy()[rows], kind="stable")]
    race_ids, market = horses["race_id"].to_numpy()[order], np.log(horses["q_final"].to_numpy()[order])[:, None]
    won, used = (horses["rank"].to_numpy(dtype=float)[order] == place), fit[order]
    power = ConditionalLogit().fit(market[used], won[used], race_starts(race_ids[used]), np.ones(1))
    probability = np.full(len(horses), np.nan)
    probability[order] = ConditionalLogit.probability(market, power, race_starts(race_ids))
    return probability, float(power[0])


def one_year(horses: pd.DataFrame, features: pd.DataFrame, places: dict[int, np.ndarray], test_year: int, folder: Path) -> None:
    usable, year, rank = horses["q_final"].notna().to_numpy(), horses["date"].dt.year.to_numpy(), horses["rank"].to_numpy(dtype=float)
    train, valid, test = year <= test_year - 2, year == test_year - 1, usable & (year == test_year)
    table, counts = horses.loc[test, _KEYS].copy(), {}
    for head, place in PLACES.items():
        if head.startswith("a"):
            rows, start = usable, places[place]
        else:
            rows = stage_rows(horses, place)
            start, counts[f"{head}_段の指数"] = stage_start(horses, place, rows, train)
        label, start = rank == place, logit(np.where(np.isfinite(start), start, 0.5))
        for family, columns in family_columns(list(features.columns)).items():
            name = f"{head}_{family}"
            table[name], counts[name] = ResidualTrainer().fit_predict(features[columns], label, start, rows & train, rows & valid, test)
            print({"当てる年": test_year, "モデル": name, "木の数": counts[name]}, flush=True)
    (folder / f"{test_year}.json").write_text(json.dumps(counts, ensure_ascii=False, indent=1), encoding="utf-8")
    table.to_parquet(folder / f"{test_year}.parquet", index=False)


if __name__ == "__main__":
    main()
