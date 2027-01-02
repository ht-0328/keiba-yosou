"""入口 H10: オッズを見ない予想（木曜の時点の1着の確率）が、確定の単勝の市場に足して効くかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h10_no_odds_forecast.py

重み（確定の市場の対数・予想の対数）を 2023〜2024年で決め、2025年1月〜2026年9月に当てる。予想は、学習に使っていない期間の予測だけを使う。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H10-オッズを見ない予想.md``。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import OUT, REPORTS  # noqa: E402
from 帯狙いの検証2027.cycles.conditional_logit import ConditionalLogit  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval, day_ratio_interval  # noqa: E402
from 帯狙いの検証2027.cycles.race_day_table import complete_races, race_day_horses  # noqa: E402

_SOURCE = REPORTS / "既存モデルの改善"
_FORECAST = _SOURCE / "predictions" / "ascore_thursday" / "ascore-win-thursday.pkl"
_TEST_FIRST = np.datetime64("2025-01-01")
_FLOOR = 1e-6
#: 2段目で買う馬の線（合わせた確率 ÷ 確定の市場の確率。1.25 は単勝の期待値 1.0 に当たる）。
_VALUE_LINES = (1.1, 1.25, 1.5)
_SPECS = {"確定の単勝だけ": ["確定"], "確定の単勝＋オッズを見ない予想": ["確定", "予想"], "オッズを見ない予想だけ": ["予想"]}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    horses = _horses()
    starts = np.flatnonzero(horses["race_id"].to_numpy() != horses["race_id"].shift().to_numpy())
    days = horses["date"].to_numpy()[starts]
    materials = {"確定": np.log(horses["q_final"].to_numpy()), "予想": np.log(np.maximum(horses["forecast"].to_numpy(), _FLOOR))}
    won = horses["won"].to_numpy()
    train_rows, train_starts = _rows(horses, starts, days < _TEST_FIRST)
    test_rows, test_starts = _rows(horses, starts, days >= _TEST_FIRST)
    base = np.log(horses["q_final"].to_numpy()[test_rows][won[test_rows]])
    table, picks = [], []
    for name, names in _SPECS.items():
        features = np.column_stack([materials[key] for key in names])
        weights = ConditionalLogit().fit(features[train_rows], won[train_rows], train_starts, np.ones(len(names)))
        probability = ConditionalLogit.probability(features[test_rows], weights, test_starts)
        gain = np.log(probability[won[test_rows]]) - base
        table.append({"材料": name, **_rounded(day_mean_interval(gain, days[days >= _TEST_FIRST])), "決めた重み": str([round(float(value), 2) for value in weights])})
        if name == "確定の単勝＋オッズを見ない予想":
            picks = _value_rows(horses.iloc[test_rows], probability)
    text = ["# H10 オッズを見ない予想（木曜の時点の1着の確率）を確定の単勝に足す", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"レース: 重みを決める {len(train_starts)}（2023〜2024年）・当てる {len(test_starts)}（2025年1月〜2026年9月）。", "",
            "「平均」は、勝ち馬に付けていた確率の対数の、確定の単勝の市場そのままとの差。", "", pd.DataFrame(table).to_markdown(index=False), "",
            "## 合わせた確率 ÷ 確定の市場 が線以上の馬を、確定オッズで 100円ずつ買ったとき（当てる期間）", "", pd.DataFrame(picks).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H10-オッズを見ない予想.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def _horses() -> pd.DataFrame:
    """確定の単勝の市場と、学習に使っていない期間の予想がそろったレースの馬。"""
    forecast = pd.read_pickle(_FORECAST)
    forecast = forecast[forecast["期間"] == "テスト"][["レースID", "馬番", "確率"]].rename(columns={"レースID": "race_id", "馬番": "no", "確率": "forecast"})
    horses = race_day_horses(_SOURCE).merge(forecast, on=["race_id", "no"], how="left")
    horses = horses[horses["race_id"].isin(set(forecast["race_id"]))]
    return complete_races(horses, ["q_final", "forecast"])


def _rows(horses: pd.DataFrame, starts: np.ndarray, races: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``races``（レースごとの真偽）に入る馬の行の番号と、その中でのレースごとの最初の行。"""
    sizes = np.diff(np.append(starts, len(horses)))
    rows = np.flatnonzero(np.repeat(races, sizes))
    return rows, np.append(0, np.cumsum(sizes[races])[:-1]).astype(np.int64)


def _value_rows(horses: pd.DataFrame, probability: np.ndarray) -> list[dict[str, object]]:
    ratio = probability / horses["q_final"].to_numpy()
    rows = []
    for line in _VALUE_LINES:
        chosen = ratio >= line
        pay = np.where(horses["won"].to_numpy()[chosen], horses["final_odds"].to_numpy()[chosen], 0.0)
        interval = day_ratio_interval(pay, np.ones(int(chosen.sum())), horses["date"].to_numpy()[chosen])
        rows.append({"線": line, "頭": int(chosen.sum()), "的中": int(horses["won"].to_numpy()[chosen].sum()),
                     "見込みの的中": round(float(probability[chosen].sum()), 1), "回収率": round(interval["比"], 3),
                     "90%の幅（下）": round(interval["90%の幅（下）"], 3), "90%の幅（上）": round(interval["90%の幅（上）"], 3)})
    return rows


def _rounded(interval: dict[str, float]) -> dict[str, float]:
    return {key: (value if key == "レース" else round(value, 5)) for key, value in interval.items()}


if __name__ == "__main__":
    main()
