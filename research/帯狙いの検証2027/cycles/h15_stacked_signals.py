"""入口 H15: H09 の倍率（オッズを使わない）に、発走前の予想の比（H06）と発走前の単勝の動き（H07）を重ねると、確定の単勝の市場に対する当たり方がさらに良くなるかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h15_stacked_signals.py

3つの信号がそろう 2025年9月〜2026年9月で、前の期間で重みを決めて後の期間（3か月ずつ）に当てる。先に ``h09_market_residual.py`` を動かしておく。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H15-信号を重ねる.md`` と、当てた期間の馬ごとの点数（``cache/H15-重ねた点数.parquet``）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import CACHE, HORSES, LATE, OUT, REPORTS  # noqa: E402
from 帯狙いの検証2027.cycles.conditional_logit import ConditionalLogit  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval  # noqa: E402
from 帯狙いの検証2027.cycles.decision_loader import DecisionLoader  # noqa: E402
from 帯狙いの検証2027.cycles.h07_odds_moves import race_starts, snapshot_share  # noqa: E402
from 帯狙いの検証2027.cycles.horse_rows import horse_rows  # noqa: E402
from 帯狙いの検証2027.cycles.relearned_model_horses import RelearnedModelHorses  # noqa: E402

_MINUTES = (120, 60, 30)
_TEST_STARTS = ("2026-01-01", "2026-04-01", "2026-07-01", "2026-10-01")
_RATIO_BOUNDS = (0.2, 5.0)
_MIN_TRAIN_RACES = 300
_MOVES = ["30→10", "60→30", "120→60"]
_SPECS = {
    "確定の単勝＋倍率": ["確定", "倍率"],
    "確定の単勝＋倍率＋1着の比": ["確定", "倍率", "1着の比"],
    "確定の単勝＋倍率＋動き3つ": ["確定", "倍率", *_MOVES],
    "確定の単勝＋倍率＋1着の比＋動き3つ": ["確定", "倍率", "1着の比", *_MOVES],
    "確定の単勝＋1着の比＋動き3つ（倍率なし）": ["確定", "1着の比", *_MOVES],
}
_BASE, _MAIN = "確定の単勝＋倍率", "確定の単勝＋倍率＋1着の比＋動き3つ"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    horses = _horses()
    materials = {
        "確定": np.log(horses["q_final"].to_numpy()), "倍率": horses["multiplier"].to_numpy(),
        "30→10": np.log(horses["q10"] / horses["q30"]).to_numpy(), "60→30": np.log(horses["q30"] / horses["q60"]).to_numpy(),
        "120→60": np.log(horses["q60"] / horses["q120"]).to_numpy(),
        "1着の比": np.log(np.clip(horses["model_win"] / horses["market_win"], *_RATIO_BOUNDS).to_numpy()),
    }
    race, won, date = horses["race"].to_numpy(), horses["won"].to_numpy(), horses["date"].to_numpy()
    gains, rows = {}, []
    for name, names in _SPECS.items():
        features = np.column_stack([materials[item] for item in names])
        probability, fitted = np.full(len(horses), np.nan), []
        for first, last in zip(_TEST_STARTS[:-1], _TEST_STARTS[1:]):
            train, test = np.flatnonzero(date < np.datetime64(first)), np.flatnonzero((date >= np.datetime64(first)) & (date < np.datetime64(last)))
            if len(np.unique(race[train])) < _MIN_TRAIN_RACES or len(test) == 0:
                continue
            weights = ConditionalLogit().fit(features[train], won[train], race_starts(race[train]), start=np.eye(len(names))[0])
            probability[test] = ConditionalLogit.probability(features[test], weights, race_starts(race[test]))
            fitted.append(np.round(weights, 2).tolist())
        if name == _MAIN:
            _save_scores(horses, probability)
        tested = np.isfinite(probability) & won
        gains[name] = pd.Series(np.log(probability[tested]) - materials["確定"][tested], index=race[tested]).groupby(level=0).mean()
        days = pd.Series(date[tested], index=race[tested]).groupby(level=0).first()
        rows.append({"材料": name, **_rounded(day_mean_interval(gains[name].to_numpy(), days.to_numpy())), "決めた重み（最後の期間）": str(fitted[-1])})
    difference = day_mean_interval((gains[_MAIN] - gains[_BASE]).to_numpy(), days.to_numpy())
    text = ["# H15 信号を重ねる（H09 の倍率 ＋ 発走前の予想の比 ＋ 発走前の単勝の動き。馬の単位）", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"3つの信号がそろったレース: {horses['race'].nunique()}（{horses['date'].min():%Y-%m-%d}〜{horses['date'].max():%Y-%m-%d}）。"
            "「平均」は、勝ち馬に付けていた確率の対数の、確定の単勝の市場そのままとの差。", "", pd.DataFrame(rows).to_markdown(index=False), "",
            f"## 「{_MAIN}」と「{_BASE}」の、同じレースでの差", "", pd.DataFrame([_rounded(difference)]).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H15-信号を重ねる.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def _save_scores(horses: pd.DataFrame, probability: np.ndarray) -> None:
    """当てた期間の馬ごとに、重ねた確率 ÷ 確定の市場 の対数（3連単に掛ける点数）をとっておく。"""
    tested = np.isfinite(probability)
    frame = horses.loc[tested, ["race_id", "no", "date", "multiplier"]].copy()
    frame["stacked"] = np.log(probability[tested] / horses["q_final"].to_numpy()[tested])
    frame.to_parquet(CACHE / "H15-重ねた点数.parquet", index=False)


def _horses() -> pd.DataFrame:
    """発走前の予想・各時刻の単勝・H09 の倍率が、全部の馬でそろったレースの馬。"""
    folder = REPORTS / "発走前のオッズで学び直す"
    decision = DecisionLoader(RelearnedModelHorses(folder / "印の成績の予測", LATE, HORSES, folder), LATE, CACHE).load()
    horses = horse_rows(decision)
    horses["race_id"] = decision.combos.rids[horses["race"].to_numpy()].astype(str)
    for minutes in _MINUTES:
        horses = horses.merge(snapshot_share(minutes), on=["race_id", "no"], how="left")
    multipliers = pd.read_parquet(CACHE / "H09-市場の残りの倍率.parquet", columns=["race_id", "no", "multiplier"])
    horses = horses.merge(multipliers, on=["race_id", "no"], how="left")
    needed = [f"q{minutes}" for minutes in _MINUTES] + ["multiplier"]
    complete = horses[needed].notna().all(axis=1).groupby(horses["race"]).transform("all")
    return horses[complete].reset_index(drop=True)


def _rounded(interval: dict[str, float]) -> dict[str, float]:
    return {key: (value if key == "レース" else round(value, 5)) for key, value in interval.items()}


if __name__ == "__main__":
    main()
