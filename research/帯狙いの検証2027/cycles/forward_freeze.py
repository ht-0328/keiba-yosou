"""入口: 2027年の仮想運用と、封をした期間の評価に使う値を固定して保存する（系統のモデル・段ごとの点数の重み・組の重み・買うレースの線）。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/forward_freeze.py

- 系統のモデルは、当てる年ごとに学ぶ（2026年用 = 学習 2024年まで・止めどき 2025年。2027年用 = 学習 2025年まで・止めどき 2026年）。値は H27 と同じ1通り。
- 段ごとの点数の重みは、2021年〜2026年9月で決めた固定の重み（H37 が 2026年10月から先に当てているものと同じ）。
- 組の重み（3連単・3連複）は、当てる年の前の年の確定の板で決める（H37・H34 と同じ）。
- 買うレースの線は、探す期間（2022〜2024年）の確定の板で、1開催日あたり2レースになる値（1レースの帯の確率。余裕は仮想運用と同じ 1.25）。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/固定した値/`` の下（モデルと ``固定した値.json``）。1回作ったモデルは作り直さない。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.combo_year import ComboYear  # noqa: E402
from 帯狙いの検証2027.analysis.combo_year_cache import ComboYearCache  # noqa: E402
from 帯狙いの検証2027.analysis.obi_rules import VIRTUAL_MARGIN, obi_stake  # noqa: E402
from 帯狙いの検証2027.analysis.paths import CACHE, COMBOS, OUT  # noqa: E402
from 帯狙いの検証2027.cycles.board_buying import settle_races  # noqa: E402
from 帯狙いの検証2027.cycles.combo_scores import attach_scores  # noqa: E402
from 帯狙いの検証2027.cycles.common_table import common_table  # noqa: E402
from 帯狙いの検証2027.cycles.conditional_logit import ConditionalLogit  # noqa: E402
from 帯狙いの検証2027.cycles.frozen_family_models import freeze_year, has_year, model_table, predict_year  # noqa: E402
from 帯狙いの検証2027.cycles.full_speed import full_speed  # noqa: E402
from 帯狙いの検証2027.cycles.h27_family_variants import variants  # noqa: E402
from 帯狙いの検証2027.cycles.h29_finish_stages import T_COLUMNS  # noqa: E402
from 帯狙いの検証2027.cycles.h34_other_tickets import sum_features  # noqa: E402
from 帯狙いの検証2027.cycles.h37_stage_scores_trifecta import FORMS, STAGE_COLUMNS, features_of, fixed_stage_weights, stage_inputs, stage_scores  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_horses import G_COLUMNS  # noqa: E402
from 帯狙いの検証2027.cycles.ticket_boards import load_board  # noqa: E402

#: 固定した値の置き場所と、その中の値の表。
FOLDER, MANIFEST = OUT / "固定した値", "固定した値.json"
#: モデルを固定する「当てる年」。
FREEZE_YEARS = (2026, 2027)
#: 仮想運用の買い方「段」の決まり（tools/帯狙い/virtual_rules.py と同じ値。余裕は ``VIRTUAL_MARGIN``）: 買う組のオッズの上限・1開催日あたりに買うレースの数。
VIRTUAL_MAX_ODDS, RACES_PER_DAY = 1000.0, 2
#: 買うレースの線を決める年（探す期間のうち、組の重みを前の年で決められる年）。
_LINE_YEARS = (2022, 2023, 2024)
_TRIFECTA_FORM = "段ごとの点数（登録した形）"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    full_speed()
    FOLDER.mkdir(parents=True, exist_ok=True)
    horses, features, _ = common_table()
    rounds = {}
    for year in FREEZE_YEARS:
        if not has_year(year, FOLDER):
            rounds[str(year)] = freeze_year(horses, features, year, FOLDER)
    stage = {name: [float(value) for value in weights] for name, weights in fixed_stage_weights(stage_inputs()).items()}
    trifecta, line = trifecta_weights_and_line()
    values = {
        "固定した日": pd.Timestamp.now().strftime("%Y-%m-%d"), "材料の列": list(features.columns), "点数の元の列": [*G_COLUMNS, *T_COLUMNS],
        "モデル": {str(year): model_table(list(features.columns), year, FOLDER) for year in FREEZE_YEARS},
        "段ごとの点数の重み": stage, "3連単の組の重み": trifecta, "3連複の組の重み": trio_weights(), "3連単の買うレースの線": line,
        "重みの並び": {"段ごとの点数の重み": "先頭は市場の指数（点数には使わない）。続きは「点数の元の列」の順",
                  "3連単の組の重み": "3連単の市場の指数・1着の馬の s1・2着の馬の s2・3着の馬の s3（当てる年ごと。前の年の確定の板で決めた）",
                  "3連複の組の重み": "3連複の市場の指数・3頭の s1 の合計・s2 の合計・s3 の合計（当てる年ごと）",
                  "3連単の買うレースの線": "1レースの帯の確率（買った組の確率の合計）。探す期間の確定の板で、1開催日あたり2レースになる値"},
        "仮想運用の余裕": VIRTUAL_MARGIN, "前の版と同じ値になるかの確かめ（2026年用のモデル。差の最大）": replay_gap(horses, features),
    }
    if rounds:
        values["木の数"] = rounds
    elif (FOLDER / MANIFEST).exists():
        values["木の数"] = json.loads((FOLDER / MANIFEST).read_text(encoding="utf-8")).get("木の数", {})
    (FOLDER / MANIFEST).write_text(json.dumps(values, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(values, ensure_ascii=False, indent=1))


def replay_gap(horses: pd.DataFrame, features: pd.DataFrame) -> float:
    """保存した 2026年用のモデルを 2026年の行に当て直した値と、前にとっておいた値（H27）の差の最大。0 に近ければ、同じモデルを作り直せている。"""
    rows = (horses["q_final"].notna() & (horses["date"].dt.year == FREEZE_YEARS[0])).to_numpy()
    again = pd.concat([horses.loc[rows, ["race_id", "no"]].reset_index(drop=True), predict_year(features[rows], FREEZE_YEARS[0], FOLDER).reset_index(drop=True)], axis=1)
    both = again.merge(variants()[["race_id", "no", *G_COLUMNS, *T_COLUMNS]], on=["race_id", "no"], suffixes=("", "_前"))
    return float(max(np.abs(both[name] - both[f"{name}_前"]).max() for name in [*G_COLUMNS, *T_COLUMNS]))


def trifecta_weights_and_line() -> tuple[dict[str, list[float]], float]:
    """（当てる年 → 前の年の確定の板で決めた3連単の重み, 買うレースの線）。"""
    scores, cache, parts = stage_scores(), ComboYearCache(COMBOS, CACHE), FORMS[_TRIFECTA_FORM]
    weights, chances, days = {}, [], 0
    previous = None
    for year in range(_LINE_YEARS[0] - 1, FREEZE_YEARS[-1]):
        current = attach_scores(cache.load(year), scores, STAGE_COLUMNS)
        if previous is not None:
            fitted = ConditionalLogit().fit(features_of(previous, parts), previous[0].payout > 0, previous[0].starts[:-1], np.array([1.0, 1.0, 0.5, 0.5]))
            if year in _LINE_YEARS:
                chances.append(race_chances(current[0], ConditionalLogit.probability(features_of(current, parts), fitted, current[0].starts[:-1])))
                days += len(np.unique(current[0].dates))
            if year in FREEZE_YEARS:
                weights[str(year)] = [float(value) for value in fitted]
        previous = current
    weights[str(FREEZE_YEARS[-1])] = [float(value) for value in ConditionalLogit().fit(features_of(previous, parts), previous[0].payout > 0, previous[0].starts[:-1],
                                                                                    np.array([1.0, 1.0, 0.5, 0.5]))]
    ranked = np.sort(np.concatenate(chances))[::-1]
    return weights, float(ranked[RACES_PER_DAY * days - 1])


def race_chances(combos: ComboYear, probability: np.ndarray) -> np.ndarray:
    """レースごとの帯の確率（仮想運用の買い方: 1,000倍未満の組を、確率 × オッズ の高い順に、帯に要る金額で 1万円まで買ったときの、買った組の確率の合計）。"""
    odds = combos.odds.astype(np.float64)
    settled = settle_races(combos, odds, probability * odds, obi_stake(odds, VIRTUAL_MARGIN), odds < VIRTUAL_MAX_ODDS, {"合": probability})
    return settled["当たる見込み（合）"].to_numpy()


def trio_weights() -> dict[str, list[float]]:
    """当てる年 → 前の年の確定の板で決めた3連複の重み。"""
    scores = stage_scores()
    weights = {}
    for year in FREEZE_YEARS:
        previous = attach_scores(load_board(COMBOS, CACHE, "3連複", year - 1), scores, STAGE_COLUMNS)
        fitted = ConditionalLogit().fit(sum_features(previous, STAGE_COLUMNS), previous[0].payout > 0, previous[0].starts[:-1], np.append(1.0, np.full(len(STAGE_COLUMNS), 0.5)))
        weights[str(year)] = [float(value) for value in fitted]
    return weights


if __name__ == "__main__":
    main()
