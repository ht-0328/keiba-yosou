"""入口 H22: 上位3頭を当てやすいレースが発走前に分かるか、その自信度が実際の当たる割合と合うかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h22_top_three.py

先に ``h20_confidence_model.py`` と ``h21_model_agreement.py`` を動かしておく。組の確率は H23 と同じ作り（重みは前の年の1年で決める）。
レースごとに、いちばん確率の高い3頭（順不同）の確率 P3 を出し、その3頭で決まったかと並べる。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H22-上位3頭を当てやすいレース.md``。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.combo_year import ComboYear  # noqa: E402
from 帯狙いの検証2027.analysis.combo_year_cache import ComboYearCache  # noqa: E402
from 帯狙いの検証2027.analysis.paths import CACHE, COMBOS, OUT, REPORTS  # noqa: E402
from 帯狙いの検証2027.cycles.combo_scores import attach_scores  # noqa: E402
from 帯狙いの検証2027.cycles.conditional_logit import ConditionalLogit  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval  # noqa: E402
from 帯狙いの検証2027.cycles.forward_weights import forward_fit  # noqa: E402
from 帯狙いの検証2027.cycles.h23_narrowing_races import CLEAN_FORM, FORMS, YEARS, combo_features  # noqa: E402
from 帯狙いの検証2027.cycles.race_conditions import CONDITIONS, race_conditions  # noqa: E402
from 帯狙いの検証2027.cycles.residual_trainer import logit  # noqa: E402
from 帯狙いの検証2027.cycles.tier_table import tier_masks  # noqa: E402
from 帯狙いの検証2027.cycles.walk_forward_multipliers import FILE  # noqa: E402

_SOURCE = REPORTS / "既存モデルの改善"
#: 数える形（登録した形と、混ざりの無い材料で学んだ系統のモデルを重ねた形）。名前 → とっておいた表と列。
_FORMS = {"倍率だけ": FORMS["倍率だけ"], CLEAN_FORM[0]: CLEAN_FORM[1:]}
#: 馬番の数（組を番号に直すのに使う）と、P3 の帯の境目、帯に届く最低のオッズ。
_NUMBERS, _EDGES, _OBI_ODDS = 19, (0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0), 100.0
#: 条件を足した式を当てる年（最初の年は式を決めるのにだけ使う）。
_FIT_TEST_YEARS = (2023, 2024, 2025, 2026)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    scores = _scores()
    cache = ComboYearCache(COMBOS, CACHE)
    tables: dict[str, list[pd.DataFrame]] = {name: [] for name in _FORMS}
    previous = None
    for year in YEARS:
        current = attach_scores(cache.load(year), scores, list(_FORMS))
        if previous is not None:
            for name in _FORMS:
                weights = ConditionalLogit().fit(combo_features(previous, name), previous[0].payout > 0, previous[0].starts[:-1], np.array([1.0, 1.0, 0.5, 0.5]))
                tables[name].append(trio_rows(current[0], ConditionalLogit.probability(combo_features(current, name), weights, current[0].starts[:-1])))
            print(year, flush=True)
        previous = current
    conditions = _conditions()
    text = ["# H22 上位3頭を当てやすいレースと、自信度の合い方", "", "JV-Data 由来の値を含むため Git の対象外。", ""]
    for name in _FORMS:
        table = pd.concat(tables[name], ignore_index=True)
        table = table.merge(conditions, on="rid", how="inner")
        text += [f"## {name}（{len(table)} レース）", "", "### (a) P3（いちばん確率の高い3頭の確率）の帯ごとの、見込みと実際", "", pd.DataFrame(_band_rows(table)).to_markdown(index=False), "",
                 "### (b) 「その3頭で決まったか」を、P3 だけで当てる式と、P3 ＋ レースの条件で当てる式の差（前の年までで決めて次の年に当てる）", "",
                 pd.DataFrame([_condition_row(table)]).to_markdown(index=False), "",
                 "### (c) P3 の高い順に絞った段ごと", "", pd.DataFrame(_tier_rows(table)).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H22-上位3頭を当てやすいレース.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def _scores() -> pd.DataFrame:
    frames = [pd.read_parquet(CACHE / file, columns=["race_id", "no", column]).rename(columns={column: name}).set_index(["race_id", "no"])
              for name, (file, column) in _FORMS.items()]
    return pd.concat(frames, axis=1, join="inner").reset_index()


def trio_rows(combos: ComboYear, probability: np.ndarray) -> pd.DataFrame:
    """レースごとの、モデルと市場のいちばん確率の高い3頭（順不同）の確率・その3頭で決まったか・その3頭の組のいちばん高いオッズ。"""
    numbers = np.sort(combos.h.astype(np.int64), axis=1)
    code = (numbers[:, 0] * _NUMBERS + numbers[:, 1]) * _NUMBERS + numbers[:, 2]
    size = _NUMBERS ** 3
    group = combos.race_of_row() * size + code
    shape = (combos.race_count, size)
    model = np.bincount(group, weights=probability, minlength=shape[0] * size).reshape(shape)
    market = np.bincount(group, weights=combos.q.astype(np.float64), minlength=shape[0] * size).reshape(shape)
    highest = np.zeros(shape[0] * size)
    np.maximum.at(highest, group, combos.odds.astype(np.float64))
    highest = highest.reshape(shape)
    races = np.arange(shape[0])
    top_model, top_market = model.argmax(axis=1), market.argmax(axis=1)
    hit_rows = np.flatnonzero(combos.payout > 0)
    actual = np.full(shape[0], -1)
    actual[combos.race_of_row()[hit_rows]] = code[hit_rows]
    table = pd.DataFrame({"rid": combos.rids, "date": combos.dates, "P3": model[races, top_model], "決まった": actual == top_model,
                          "市場のP3": market[races, top_market], "市場の3頭で決まった": actual == top_market, "同じ3頭": top_model == top_market,
                          "市場から見たモデルの3頭": market[races, top_model], "帯に届く組がある": highest[races, top_model] >= _OBI_ODDS})
    return table[actual >= 0].reset_index(drop=True)


def _conditions() -> pd.DataFrame:
    """レースごとの条件（``race_conditions.py`` の8つ）。"""
    horses = pd.read_parquet(CACHE / FILE, columns=["row", "race_id"])
    table = race_conditions(_SOURCE, horses["row"].to_numpy(), horses["race_id"].to_numpy())
    table["rid"] = horses["race_id"].astype(np.int64).to_numpy()
    return table.drop_duplicates("rid")


def _band_rows(table: pd.DataFrame) -> list[dict[str, object]]:
    rows = []
    band = np.searchsorted(_EDGES, table["P3"].to_numpy(), side="right") - 1
    for at in range(len(_EDGES) - 1):
        part = table[band == at]
        if part.empty:
            continue
        expected = float(part["P3"].sum())
        rows.append({"P3（以上）": _EDGES[at], "レース": len(part), "見込み": round(expected, 1), "決まった": int(part["決まった"].sum()),
                     "決まった ÷ 見込み": round(float(part["決まった"].sum()) / max(expected, 1e-9), 3),
                     "市場の3頭で決まった": int(part["市場の3頭で決まった"].sum()), "市場の見込み": round(float(part["市場のP3"].sum()), 1)})
    return rows


def _condition_row(table: pd.DataFrame) -> dict[str, object]:
    """1レースを「決まった」「決まらない」の2行にして、条件付きロジットで当てる（2行目の材料は全部 0）。"""
    ordered = table.sort_values(["date", "rid"], kind="stable").reset_index(drop=True)
    hit = ordered["決まった"].to_numpy()
    base = np.column_stack([logit(ordered["P3"].to_numpy()), np.ones(len(ordered))])
    full = np.column_stack([base, ordered[list(CONDITIONS)].to_numpy()])
    years, race_ids = np.repeat(ordered["date"].dt.year.to_numpy(), 2), np.repeat(ordered["rid"].to_numpy(), 2)
    won = np.column_stack([hit, ~hit]).ravel()
    gains = {}
    for name, features in (("base", base), ("full", full)):
        stacked = np.zeros((len(ordered) * 2, features.shape[1]))
        stacked[0::2] = features
        result = forward_fit(stacked, won, race_ids, years, _FIT_TEST_YEARS)
        gains[name] = np.log(result.probability[won])
    known = np.isfinite(gains["base"])
    interval = day_mean_interval((gains["full"] - gains["base"])[known], ordered["date"].to_numpy()[known])
    return {key: (value if key == "レース" else round(value, 5)) for key, value in interval.items()}


def _tier_rows(table: pd.DataFrame) -> list[dict[str, object]]:
    rows = []
    for share, kept in tier_masks(table["P3"].to_numpy(), table["date"].dt.year.to_numpy()).items():
        part = table[kept]
        rows.append({"残す割合": share, "レース": len(part), "P3 の下の端": round(float(part["P3"].min()), 3), "P3 の平均": round(float(part["P3"].mean()), 3),
                     "決まった割合": round(float(part["決まった"].mean()), 3), "市場の3頭で決まった割合": round(float(part["市場の3頭で決まった"].mean()), 3),
                     "市場と同じ3頭の割合": round(float(part["同じ3頭"].mean()), 3), "P3 ÷ 市場から見た確率": round(float(part["P3"].sum() / part["市場から見たモデルの3頭"].sum()), 3),
                     "出走頭数（置き直した値）": round(float(part["出走頭数"].mean()), 2), "帯に届く組がある割合": round(float(part["帯に届く組がある"].mean()), 3)})
    return rows


if __name__ == "__main__":
    main()
