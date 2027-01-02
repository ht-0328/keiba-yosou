"""入口 H03: 馬の単位で、発走前に見える信号（発走前のオッズで作った予想の比）が、確定の単勝の市場に足して効くかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h03_horse_signals.py

前の期間で重みを決めて、後の期間に当てる。主な指標は、勝ち馬に付けていた確率の対数の、確定の単勝の市場そのままとの差。
あわせて、発走前の単勝オッズと発走前の信号だけで選んだ馬の単勝を、確定の払戻で精算した回収率も出す（こちらは買い方として成り立つ形）。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H03-馬の単位の信号.md``。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import CACHE, LATE, OUT, REPORTS  # noqa: E402
from 帯狙いの検証2027.cycles.conditional_logit import ConditionalLogit  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval  # noqa: E402
from 帯狙いの検証2027.cycles.decision_loader import DecisionLoader  # noqa: E402
from 帯狙いの検証2027.cycles.production_model_horses import ProductionModelHorses  # noqa: E402
from 帯狙いの検証2027.cycles.horse_rows import horse_rows  # noqa: E402

_FOLDS = ((("2026-04-01", "2026-06-30"), ("2026-07-01", "2026-09-30")), (("2026-04-01", "2026-09-30"), ("2026-10-01", "2026-12-31")))
#: 比の上限と下限（本番の組の確率と同じ）。
_RATIO_BOUNDS = (0.2, 5.0)
#: 材料の組み合わせ。最初の材料が市場（確定か発走前）。
_SPECS = {
    "確定の単勝だけ": ["確定の単勝"],
    "確定の単勝＋1着の比": ["確定の単勝", "1着の比"],
    "確定の単勝＋3着以内の比": ["確定の単勝", "3着以内の比"],
    "確定の単勝＋1着の比＋3着以内の比": ["確定の単勝", "1着の比", "3着以内の比"],
    "確定の単勝＋発走前の単勝（票の動きの診断）": ["確定の単勝", "発走前の単勝"],
    "発走前の単勝だけ": ["発走前の単勝"],
    "発走前の単勝＋1着の比": ["発走前の単勝", "1着の比"],
    "発走前の単勝＋1着の比＋3着以内の比": ["発走前の単勝", "1着の比", "3着以内の比"],
}
_VALUE_FLOORS = (1.0, 1.1, 1.2, 1.5)


def main() -> None:
    horses = horse_rows(DecisionLoader(ProductionModelHorses(REPORTS / "発走前のオッズで学び直す"), LATE, CACHE).load())
    materials = {
        "確定の単勝": np.log(horses["q_final"].to_numpy()), "発走前の単勝": np.log(horses["q10"].to_numpy()),
        "1着の比": np.log(np.clip(horses["model_win"] / horses["market_win"], *_RATIO_BOUNDS).to_numpy()),
        "3着以内の比": np.log(np.clip(horses["model_top3"] / horses["market_top3"], *_RATIO_BOUNDS).to_numpy()),
    }
    race, won, date = horses["race"].to_numpy(), horses["won"].to_numpy(), horses["date"].to_numpy()
    gains, picks = [], []
    base = {}
    for name, names in _SPECS.items():
        features = np.column_stack([materials[item] for item in names])
        probability, fitted = np.full(len(horses), np.nan), []
        for fit_span, test_span in _FOLDS:
            train, test = _inside(date, fit_span), _inside(date, test_span)
            weights = ConditionalLogit().fit(features[train], won[train], _starts(race[train]), start=np.eye(len(names))[0])
            probability[test] = ConditionalLogit.probability(features[test], weights, _starts(race[test]))
            fitted.append(np.round(weights, 3).tolist())
        tested = np.isfinite(probability) & won
        log_chance = pd.Series(np.log(probability[tested]), index=race[tested]).groupby(level=0).mean()
        base.setdefault(names[0], pd.Series(materials[names[0]][tested], index=race[tested]).groupby(level=0).mean())
        gain = (log_chance - base[names[0]]).to_numpy()
        days = pd.Series(date[tested], index=race[tested]).groupby(level=0).first().to_numpy()
        gains.append({"材料": name, **_rounded(day_mean_interval(gain, days)), "決めた重み": str(fitted)})
        if names[0] == "発走前の単勝":
            picks += _pick_rows(name, horses, probability)
    text = ["# H03 馬の単位の信号（前の期間で重みを決めて、後の期間に当てた）", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            "## 1. 勝ち馬に付けていた確率の対数（レースごと）。市場そのまま（確定の単勝か、発走前の単勝）との差", "", pd.DataFrame(gains).to_markdown(index=False), "",
            "## 2. 発走前の単勝オッズと発走前の信号だけで選んだ馬の単勝（期待値 = 確率 × 発走前の単勝オッズ。確定の払戻で精算）", "", pd.DataFrame(picks).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H03-馬の単位の信号.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text))


def _pick_rows(name: str, horses: pd.DataFrame, probability: np.ndarray) -> list[dict[str, object]]:
    """期待値の下限ごとに、選んだ馬の数・的中・確定の払戻での回収率と、発走前のオッズのままなら何%だったか。"""
    rows = []
    value = probability * horses["win10"].to_numpy()
    paid, early = np.where(horses["won"], horses["win_final"], 0.0), np.where(horses["won"], horses["win10"], 0.0)
    for floor in _VALUE_FLOORS:
        picked = np.isfinite(value) & (value >= floor)
        rows.append({"材料": name, "期待値の下限": floor, "選んだ馬": int(picked.sum()), "的中": int((picked & horses["won"].to_numpy()).sum()),
                     "見込んだ回収率": round(float(value[picked].mean()), 3) if picked.any() else float("nan"),
                     "確定の払戻での回収率": round(float(paid[picked].mean()), 3) if picked.any() else float("nan"),
                     "発走前のオッズのままなら": round(float(early[picked].mean()), 3) if picked.any() else float("nan")})
    return rows


def _inside(date: np.ndarray, span: tuple[str, str]) -> np.ndarray:
    return np.flatnonzero((date >= np.datetime64(span[0])) & (date <= np.datetime64(span[1])))


def _starts(race: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.append(True, race[1:] != race[:-1]))


def _rounded(row: dict[str, float]) -> dict[str, float]:
    return {key: round(value, 5) if isinstance(value, float) else value for key, value in row.items()}


if __name__ == "__main__":
    main()
