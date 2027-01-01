"""入口（H19〜H23 の下ごしらえ）: 市場の読み違いを学ぶモデルを年ごとに学び直し、全部の材料の倍率と、系統ごとの倍率を馬ごとに付ける。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/walk_forward_multipliers.py

- 作りは H09 と同じ（出発点は確定の単勝の市場・材料はそのレースのオッズを含まない列・学習の値は1通り）。
- 当てる年は 2020年〜2026年（学習はその2年前まで・止めどきは前の年）。モデルは、全部の材料の1つと、系統ごとの5つ（``signal_families.py``）。
- 注意: 長い表の「展開の予想」「展開スコア」の列は、別のモデルを通じてそのレースの確定オッズを間接的に含む。全部の材料のモデルと「展開」の系統の倍率は、
  厳密には「オッズを使わない」と言えない（docs/04 の H09・H21 の行）。混ざりの無い倍率は ``h24_stacked_common.py`` が作る。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/cache/年ごとの倍率と系統.parquet``（列 g_全部・g_<系統> は倍率の対数）と、木の数の表。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import CACHE, OUT, REPORTS  # noqa: E402
from 帯狙いの検証2027.cycles.full_speed import full_speed  # noqa: E402
from 帯狙いの検証2027.cycles.h09_market_residual import ODDS_COLUMNS  # noqa: E402
from 帯狙いの検証2027.cycles.race_day_table import TABLE, race_day_horses  # noqa: E402
from 帯狙いの検証2027.cycles.residual_trainer import ResidualTrainer, as_categories, logit  # noqa: E402
from 帯狙いの検証2027.cycles.signal_families import family_columns  # noqa: E402

_SOURCE = REPORTS / "既存モデルの改善"
#: 当てる年。
TEST_YEARS = (2020, 2021, 2022, 2023, 2024, 2025, 2026)
#: とっておく表の名前。
FILE = "年ごとの倍率と系統.parquet"
_ALL = "全部"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    full_speed()
    horses = race_day_horses(_SOURCE)
    features = as_categories(pd.read_pickle(_SOURCE / TABLE / "features.pkl").drop(columns=list(ODDS_COLUMNS)))
    models = {_ALL: list(features.columns), **family_columns(list(features.columns))}
    usable = horses["q_final"].notna().to_numpy()
    start = logit(horses["q_final"].to_numpy())
    label = horses["won"].to_numpy()
    year = horses["date"].dt.year.to_numpy()
    notes = []
    for name, columns in models.items():
        horses[f"g_{name}"] = np.nan
        part = features[columns]
        for test_year in TEST_YEARS:
            train, valid, test = usable & (year <= test_year - 2), usable & (year == test_year - 1), usable & (year == test_year)
            horses.loc[test, f"g_{name}"], rounds = ResidualTrainer().fit_predict(part, label, start, train, valid, test)
            notes.append({"モデル": name, "材料の数": len(columns), "当てる年": test_year, "学習の行": int(train.sum()), "木の数": rounds})
            print(notes[-1], flush=True)
    horses[horses[f"g_{_ALL}"].notna()].to_parquet(CACHE / FILE, index=False)
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "下ごしらえ-年ごとの倍率と系統.md").write_text("\n".join(["# 年ごとに学び直した倍率（全部の材料・系統ごと）の木の数", "", pd.DataFrame(notes).to_markdown(index=False), ""]), encoding="utf-8")


if __name__ == "__main__":
    main()
