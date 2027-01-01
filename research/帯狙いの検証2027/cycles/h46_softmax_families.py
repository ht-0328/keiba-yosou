"""入口 H46 の下ごしらえ: 1着用の読み違いのモデルを、レースの中の softmax で年ごとに学んで当てる。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h46_softmax_families.py          # 全部の年（約 20分）
    uv run python research/帯狙いの検証2027/cycles/h46_softmax_families.py 2025     # その年だけ

- 系統・木の学習の値・年の分け方は今の1着用（H27）と同じ。違うのは損失だけ（馬ごとの2値 → レースの中で勝ち馬に置いた確率の対数）。
- 学習と止めどきには、勝ち馬がちょうど1頭いるレースだけを使う。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/cache/H46-レースの中で学んだモデル/<年>.parquet``（列: race_id・date・no と x_<系統>）・木の数の ``<年>.json``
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
from 帯狙いの検証2027.cycles.full_speed import full_speed  # noqa: E402
from 帯狙いの検証2027.cycles.h27_family_variants import YEARS  # noqa: E402
from 帯狙いの検証2027.cycles.signal_families import FAMILIES, family_columns  # noqa: E402
from 帯狙いの検証2027.cycles.softmax_residual_trainer import SoftmaxResidualTrainer  # noqa: E402

FOLDER = "H46-レースの中で学んだモデル"
X_COLUMNS = [f"x_{family}" for family in FAMILIES]
_KEYS = ["race_id", "date", "no"]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    years = [int(value) for value in sys.argv[1:]] or list(YEARS)
    full_speed()
    horses, features, _ = common_table()
    folder = CACHE / FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    for test_year in years:
        if not (folder / f"{test_year}.parquet").exists():
            one_year(horses, features, test_year, folder)


def softmax_scores() -> pd.DataFrame:
    """年ごとの表をつないだ馬の単位の表（列: race_id・date・no と ``X_COLUMNS``）。"""
    return pd.concat([pd.read_parquet(CACHE / FOLDER / f"{year}.parquet") for year in YEARS], ignore_index=True)


def one_year(horses: pd.DataFrame, features: pd.DataFrame, test_year: int, folder: Path) -> None:
    usable, year, won = horses["q_final"].notna().to_numpy(), horses["date"].dt.year.to_numpy(), horses["won"].to_numpy()
    winners = pd.Series(usable & won).groupby(horses["race_id"].to_numpy()).transform("sum").to_numpy()
    decided = usable & (winners == 1)
    train, valid, test = decided & (year <= test_year - 2), decided & (year == test_year - 1), usable & (year == test_year)
    market, race_ids = np.log(horses["q_final"].fillna(1.0).to_numpy()), horses["race_id"].to_numpy()
    table, counts = horses.loc[test, _KEYS].copy(), {}
    for family, columns in family_columns(list(features.columns)).items():
        name = f"x_{family}"
        table[name], counts[name] = SoftmaxResidualTrainer().fit_predict(features[columns], won, market, race_ids, train, valid, test)
        print({"当てる年": test_year, "モデル": name, "木の数": counts[name]}, flush=True)
    (folder / f"{test_year}.json").write_text(json.dumps(counts, ensure_ascii=False, indent=1), encoding="utf-8")
    table.to_parquet(folder / f"{test_year}.parquet", index=False)


if __name__ == "__main__":
    main()
