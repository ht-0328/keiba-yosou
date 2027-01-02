"""入口 H01 の続き（診断）: 確定オッズの検証で見えた「手がかり」が、何の情報から来ていたかを切り分ける。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h01c_decompose.py

確定の3連単の市場の確率に、材料を1つずつ足して、前の期間で決めた重みを後の期間に当てたときの、当たった組の対数の確率の伸びを比べる。
材料: 単勝オッズから Harville の式で出した組の確率（確定の単勝・発走前の単勝）、予想の比（確定オッズで作った予想・発走前のオッズで作った予想）。
確定オッズを材料に使うので、買い方ではない。出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H01c-手がかりの切り分け.md``。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.combo_year_cache import ComboYearCache  # noqa: E402
from 帯狙いの検証2027.analysis.paths import CACHE, COMBOS, LATE, OUT, REPORTS  # noqa: E402
from 帯狙いの検証2027.cycles.combo_parts import winner_log  # noqa: E402
from 帯狙いの検証2027.cycles.conditional_logit import ConditionalLogit  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval  # noqa: E402
from 帯狙いの検証2027.cycles.decision_loader import DecisionLoader  # noqa: E402
from 帯狙いの検証2027.cycles.production_model_horses import ProductionModelHorses  # noqa: E402
from 帯狙いの検証2027.cycles.decision_set import DecisionSet  # noqa: E402

_FLOOR = 1e-12
#: （重みを決める期間, 当てる期間）。
_FOLDS = ((("2026-04-01", "2026-06-30"), ("2026-07-01", "2026-09-30")), (("2026-04-01", "2026-09-30"), ("2026-10-01", "2026-12-31")))
#: 材料の組み合わせ（最初の材料はいつも確定の3連単の市場）。
_SPECS = {
    "確定の3連単だけ": ["確定の3連単"],
    "＋確定の単勝の Harville": ["確定の3連単", "確定の単勝の Harville"],
    "＋発走前の単勝の Harville": ["確定の3連単", "発走前の単勝の Harville"],
    "＋発走前の予想の比": ["確定の3連単", "発走前の予想の比"],
    "＋発走前の単勝の Harville＋発走前の予想の比": ["確定の3連単", "発走前の単勝の Harville", "発走前の予想の比"],
    "＋確定の単勝の Harville＋発走前の予想の比": ["確定の3連単", "確定の単勝の Harville", "発走前の予想の比"],
    "＋確定オッズで作った予想の比": ["確定の3連単", "確定オッズで作った予想の比"],
    "＋確定オッズで作った予想の Harville と比": ["確定の3連単", "確定オッズで作った予想の Harville", "確定オッズで作った予想の比"],
    "＋確定の単勝の Harville＋確定オッズで作った予想の比": ["確定の3連単", "確定の単勝の Harville", "確定オッズで作った予想の比"],
}


def main() -> None:
    decision = DecisionLoader(ProductionModelHorses(REPORTS / "発走前のオッズで学び直す"), LATE, CACHE).load()
    combos = decision.combos
    materials = _materials(decision)
    starts, winners, race = combos.starts[:-1], combos.payout > 0, combos.race_of_row()
    base = winner_log(combos, combos.q.astype(np.float64))
    rows = []
    for name, names in _SPECS.items():
        features = np.column_stack([materials[item] for item in names])
        usable = np.add.reduceat(np.isfinite(features).all(axis=1).astype(np.int64), starts) == np.diff(combos.starts)
        gains, dates, fitted = [], [], []
        for fit_span, test_span in _FOLDS:
            train, test = _rows(combos, usable, race, fit_span), _rows(combos, usable, race, test_span)
            if train[1].size < 300 or test[1].size < 100:
                continue
            weights = ConditionalLogit().fit(features[train[0]], winners[train[0]], _starts(race[train[0]]), start=np.eye(len(names))[0])
            probability = np.full(len(race), np.nan)
            probability[test[0]] = ConditionalLogit.probability(features[test[0]], weights, _starts(race[test[0]]))
            gain = (winner_log(combos, np.nan_to_num(probability, nan=1.0)) - base)[test[1]]
            gains.append(gain)
            dates.append(combos.dates[test[1]])
            fitted.append(np.round(weights, 3).tolist())
        gain, day = np.concatenate(gains), np.concatenate(dates)
        known = np.isfinite(gain)
        rows.append({"材料": name, "当てた期間の数": len(gains), **_rounded(day_mean_interval(gain[known], day[known])), "決めた重み": str(fitted)})
    text = ["# H01c 手がかりの切り分け（確定の3連単の市場に、材料を足したときの伸び。診断）", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            "「平均」は、当てる期間のレースごとの、当たった組の対数の確率の、確定の3連単の市場そのままとの差。確定オッズで作った予想は 2026年9月までしか無いので、当てる期間は 7〜9月だけ。", "",
            pd.DataFrame(rows).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H01c-手がかりの切り分け.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text))


def _materials(decision: DecisionSet) -> dict[str, np.ndarray]:
    combos = decision.combos
    final_hv, final_lr = _final_model(decision)
    return {
        "確定の3連単": np.log(np.maximum(combos.q.astype(np.float64), _FLOOR)),
        "確定の単勝の Harville": np.log(np.maximum(_harville(decision, "win_final"), _FLOOR)),
        "発走前の単勝の Harville": np.log(np.maximum(_harville(decision, "win10"), _FLOOR)),
        "発走前の予想の比": combos.lr.astype(np.float64),
        "確定オッズで作った予想の Harville": final_hv,
        "確定オッズで作った予想の比": final_lr,
    }


def _harville(decision: DecisionSet, odds_name: str) -> np.ndarray:
    """単勝オッズの逆数（レースで合計 1）から Harville の式で出した組の確率（そろえる前）。オッズの無い馬を含む組は NaN。"""
    inverse = 1.0 / decision.horse[odds_name]
    share = inverse / np.nansum(inverse, axis=1, keepdims=True)
    race, numbers = decision.combos.race_of_row(), decision.combos.h.astype(np.int64)
    w1, w2, w3 = (share[race, numbers[:, place]] for place in range(3))
    return w1 * w2 / np.maximum(1 - w1, 1e-6) * w3 / np.maximum(1 - w1 - w2, 1e-6)


def _final_model(decision: DecisionSet) -> tuple[np.ndarray, np.ndarray]:
    """確定オッズで作った予想（組の表のとっておき）の Harville の対数と比の対数を、同じ組の行に合わせる。無い行は NaN。"""
    combos, final = decision.combos, ComboYearCache(COMBOS, CACHE).load(2026)
    mine = _keys(combos.rids[combos.race_of_row()], combos.h)
    theirs = _keys(final.rids[final.race_of_row()], final.h)
    order = np.argsort(theirs)
    at = np.clip(np.searchsorted(theirs[order], mine), 0, len(theirs) - 1)
    found = theirs[order][at] == mine
    hv = np.where(found, np.log(np.maximum(final.hv[order][at].astype(np.float64), _FLOOR)), np.nan)
    lr = np.where(found, final.lr[order][at].astype(np.float64), np.nan)
    return hv, lr


def _keys(rids: np.ndarray, numbers: np.ndarray) -> np.ndarray:
    numbers = numbers.astype(np.int64)
    return rids * 1_000_000 + numbers[:, 0] * 10_000 + numbers[:, 1] * 100 + numbers[:, 2]


def _rows(combos, usable: np.ndarray, race: np.ndarray, span: tuple[str, str]) -> tuple[np.ndarray, np.ndarray]:
    """（期間の中で材料のそろったレースの行, そのレースの番号）。"""
    races = np.flatnonzero(usable & (combos.dates >= np.datetime64(span[0])) & (combos.dates <= np.datetime64(span[1])))
    return np.flatnonzero(np.isin(race, races)), races


def _starts(race: np.ndarray) -> np.ndarray:
    """並んだ行の、レースごとの最初の行。"""
    return np.flatnonzero(np.append(True, race[1:] != race[:-1]))


def _rounded(row: dict[str, float]) -> dict[str, float]:
    return {key: round(value, 5) if isinstance(value, float) else value for key, value in row.items()}


if __name__ == "__main__":
    main()
