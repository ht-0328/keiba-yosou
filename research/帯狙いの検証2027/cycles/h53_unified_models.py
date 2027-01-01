"""入口 H53 の下ごしらえ: 着順の段（1着・2着・3着）の3つの問題の行を重ねて、段の番号を材料に足した1つのモデルを、系統ごと・年ごとに学んで当てる。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h53_unified_models.py          # 全部の年
    uv run python research/帯狙いの検証2027/cycles/h53_unified_models.py 2025     # その年だけ

- 段ごとの行（その段に並ぶ馬・「その段でいちばん上に来る」が正解・出発点は段ごとの割り引いた Harville）は H45 の作り方 B と同じ。
- 3つの段の行を1つの表に重ね、材料に段の番号（1・2・3）の列を足して、系統ごとに1つのモデルで学ぶ。
- 当てるときは、その年の全部の馬に、段の番号を 1・2・3 と置いて3回当てる（列の頭 u1・u2・u3）。
- 系統・学習の値・年の分け方は今の系統のモデル（H27）と同じ。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/cache/H53-統合モデル/<年>.parquet``（列: race_id・date・no と <頭>_<系統>）・木の数と段の指数の ``<年>.json``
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
from 帯狙いの検証2027.cycles.h45_place_models import stage_rows, stage_start  # noqa: E402
from 帯狙いの検証2027.cycles.residual_trainer import ResidualTrainer, logit  # noqa: E402
from 帯狙いの検証2027.cycles.signal_families import FAMILIES, family_columns  # noqa: E402

FOLDER = "H53-統合モデル"
#: 列の頭 → 段の番号（その段で決まる着順）。
HEADS = {"u1": 1, "u2": 2, "u3": 3}
#: 材料に足す、段の番号の列の名前。
STAGE_COLUMN = "着順の段"
_KEYS = ["race_id", "date", "no"]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    years = [int(value) for value in sys.argv[1:]] or list(YEARS)
    full_speed()
    horses, features, _ = common_table()
    if STAGE_COLUMN in features.columns:
        raise ValueError(f"材料に、段の番号と同じ名前の列がある: {STAGE_COLUMN}")
    folder = CACHE / FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    for test_year in years:
        if not (folder / f"{test_year}.parquet").exists():
            one_year(horses, features, test_year, folder)


def unified_scores() -> pd.DataFrame:
    """年ごとの表をつないだ馬の単位の表（列: race_id・date・no と、``unified_columns`` の列）。"""
    return pd.concat([pd.read_parquet(CACHE / FOLDER / f"{year}.parquet") for year in YEARS], ignore_index=True)


def unified_columns(head: str) -> list[str]:
    """列の頭（u1・u2・u3）の、系統ごとの列の名前。"""
    return [f"{head}_{family}" for family in FAMILIES]


def one_year(horses: pd.DataFrame, features: pd.DataFrame, test_year: int, folder: Path) -> None:
    usable, year, rank = horses["q_final"].notna().to_numpy(), horses["date"].dt.year.to_numpy(), horses["rank"].to_numpy(dtype=float)
    train, valid, test = year <= test_year - 2, year == test_year - 1, usable & (year == test_year)
    table, counts = horses.loc[test, _KEYS].copy(), {}
    problems = []
    for head, place in HEADS.items():
        rows = stage_rows(horses, place)
        start, counts[f"{head}_段の指数"] = stage_start(horses, place, rows, train)
        problems.append((place, rows & (train | valid), rank == place, logit(np.where(np.isfinite(start), start, 0.5))))
    label = np.concatenate([hit[rows] for _, rows, hit, _ in problems])
    start = np.concatenate([value[rows] for _, rows, _, value in problems])
    in_train = np.concatenate([train[rows] for _, rows, _, _ in problems])
    for family, columns in family_columns(list(features.columns)).items():
        stacked = pd.concat([features.loc[rows, columns].assign(**{STAGE_COLUMN: place}) for place, rows, _, _ in problems], ignore_index=True)
        model, rounds = ResidualTrainer().fit(stacked, label, start, in_train, ~in_train)
        counts[f"統合_{family}"] = rounds
        for head, place in HEADS.items():
            table[f"{head}_{family}"] = model.predict(features.loc[test, columns].assign(**{STAGE_COLUMN: place}), raw_score=True, num_iteration=rounds)
        print({"当てる年": test_year, "モデル": f"統合_{family}", "木の数": rounds, "学習の行": int(in_train.sum()), "止めどきの行": int((~in_train).sum())}, flush=True)
    (folder / f"{test_year}.json").write_text(json.dumps(counts, ensure_ascii=False, indent=1), encoding="utf-8")
    table.to_parquet(folder / f"{test_year}.parquet", index=False)


if __name__ == "__main__":
    main()
