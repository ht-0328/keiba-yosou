"""予想の作り直し: 材料の組と学ぶ範囲を変えて、ファイナルの1〜3着をどれだけ当てられるかを比べる。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/kochi/k04_models.py" <名前> [<名前> …]

- 年 Y のファイナルは、Y より前の年の高知のレースだけで学んだモデルで当てる（学ぶときは確定オッズ、当てるときは買う時刻のオッズ）。
- 木の本数は、2018 年までで学んで 2019 年の高知の全レースで確かめた数（作る・選ぶの期間を見ない）。年が進んで行が増えた分だけ、少し増やす。
出力は data/scores-<名前>-K<K>.parquet（race_id・horse_no・s1・s2・s3）。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import here  # noqa: E402
import common  # noqa: E402
import market  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import stage_model  # noqa: E402

from 高知ファイナルの買い目.final_columns import FEATURES, MARKET  # noqa: E402

MINUTES = (10, 8)
YEARS = range(2020, 2027)
MARKET_NOW = ["lm", "lm_gap", "pop_now", "pop_gap", "entropy", "top_share"]
STEPS = (25, 50, 75, 100, 150, 200, 300, 400)


def groups(table: pd.DataFrame) -> dict[str, list[str]]:
    def start(prefix: str) -> list[str]:
        return [name for name in table.columns if name.startswith(prefix)]
    tool = [name for name in FEATURES if name not in MARKET]
    return {"道具": tool, "不利": start("g_") + start("s_"), "相手": start("n_"), "能力": [name for name in start("a_") if name.endswith("_c")], "地方": start("f_")}


#: 名前 → （材料の組, 学ぶ範囲, ファイナルの重み）
PLANS = {
    "道具": (("道具",), "全部", 1.0),
    "道具+不利": (("道具", "不利"), "全部", 1.0),
    "道具+能力": (("道具", "能力"), "全部", 1.0),
    "地方+能力": (("地方", "能力"), "全部", 1.0),
    "全材料": (("道具", "不利", "相手", "能力", "地方"), "全部", 1.0),
    "全材料-同距離": (("道具", "不利", "相手", "能力", "地方"), "距離", 1.0),
    "全材料-下級": (("道具", "不利", "相手", "能力", "地方"), "下級", 1.0),
    "全材料-重み5": (("道具", "不利", "相手", "能力", "地方"), "全部", 5.0),
    "全材料-ファイナルだけ": (("道具", "不利", "相手", "能力", "地方"), "ファイナル", 1.0),
}


def scope(table: pd.DataFrame, name: str) -> pd.DataFrame:
    if name == "距離":
        return table[table["distance_m"].between(1300, 1600) & (table["field_size"] >= 9)]
    if name == "下級":          # ファイナルと同じ、いちばん下のほうのクラス（クラスの順が、その時点までのファイナルのふつうの値以下）
        level = table.loc[table["is_target"], "class_order"].max()
        return table[table["class_order"] <= level]
    return table[table["is_target"]] if name == "ファイナル" else table


def learn_table(columns: list[str] | None = None) -> pd.DataFrame:
    table = pd.read_parquet(here.table_file(), columns=columns)
    usable = table[(table["win_odds"] > 0) & table["ran"].astype(bool)]
    return market.market_columns(usable, "win_odds")


def tree_counts(learn: pd.DataFrame, features: list[str], where: str, weight: float) -> tuple[int, int]:
    """2018 年までで学び、2019 年の高知（範囲がファイナルだけのときは、ファイナル）で確かめた、1着の木と 2・3着の木の本数。"""
    past, valid = scope(learn[learn["race_date"] < "2019-01-01"], where), learn[learn["race_date"].str[:4] == "2019"]
    model = stage_model.StageModel.fit(past, features, (max(STEPS), max(STEPS)), range(1), weight)
    data, best = valid[features].astype("float32"), []
    for boosters, powers, stages in ((model.first, model.powers[:1], (1,)), (model.later, model.powers[1:], (2, 3))):
        found = {0: _pilot_score(valid, stages, powers, np.zeros(len(valid)))}
        found.update({trees: _pilot_score(valid, stages, powers, boosters[0].predict(data, raw_score=True, num_iteration=trees)) for trees in STEPS})
        best.append(max(found, key=found.get))
        print("   木の本数ごとの対数尤度:", {key: round(value, 4) for key, value in found.items()}, flush=True)
    return best[0], best[1]


def _pilot_score(valid: pd.DataFrame, stages: tuple[int, ...], powers: tuple[float, ...], gap: np.ndarray) -> float:
    total = 0.0
    for stage, power in zip(stages, powers):
        rows = valid.assign(score=power * valid["lm"] + gap)
        rows = stage_model.stage_rows(rows, stage)
        logp = rows["score"] - rows.groupby("race_id")["score"].transform(np.logaddexp.reduce)
        total += float(logp[rows["label"] == 1].mean())
    return total


def main() -> None:
    common.lower_priority()
    started = time.perf_counter()
    learn = learn_table()
    applied = {k: market.finals(pd.read_parquet(here.table_file()), k) for k in MINUTES}
    kinds = groups(learn)
    for name in sys.argv[1:] or list(PLANS):
        parts, where, weight = PLANS[name]
        features = list(dict.fromkeys([column for part in parts for column in kinds[part]] + MARKET_NOW))
        trees = tree_counts(learn, features, where, weight)
        base_rows, found, powers = len(scope(learn[learn["race_date"] < "2019-01-01"], where)), {k: [] for k in MINUTES}, {}
        for year in YEARS:
            past = scope(learn[learn["race_date"] < f"{year}-01-01"], where)
            grow = (len(past) / base_rows) ** 0.5
            model = stage_model.StageModel.fit(past, features, tuple(int(round(count * grow)) for count in trees), final_weight=weight)
            powers[year] = model.powers
            for k, rows in applied.items():
                now = rows[rows["race_date"].str[:4] == str(year)]
                found[k].append(model.scores(now))
        for k, rows in found.items():
            pd.concat(rows, ignore_index=True).to_parquet(here.DATA / f"scores-{name}-K{k}.parquet", index=False)
        (here.DATA / f"scores-{name}.json").write_text(json.dumps({"木": trees, "λ": {str(year): value for year, value in powers.items()}, "材料": len(features)}, ensure_ascii=False), encoding="utf-8")
        print(f"{name}: 材料 {len(features)}・木 {trees}（{time.perf_counter() - started:.0f} 秒）", flush=True)


if __name__ == "__main__":
    main()
