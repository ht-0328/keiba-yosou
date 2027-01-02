"""入口 H06: H01 の数え直し。発走前に全部の材料が見えるモデルの発走前の予測が、確定の市場に足して効くかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h06_relearned_model.py

前の期間で重みを決めて、後の期間（3か月ずつ）に当てる。3連単の組（確定の3連単の市場に足す）と、馬（確定の単勝の市場に足す）の両方で数える。
同じ行を確定オッズで予測したものも並べる（比べるための参考。買い目を決める材料にはしない）。
確定オッズで組を選ぶ表は診断で、買い方ではない。出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H06-材料のそろったモデルで数え直し.md``。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import CACHE, HORSES, LATE, OUT, REPORTS  # noqa: E402
from 帯狙いの検証2027.cycles.combo_parts import winner_log  # noqa: E402
from 帯狙いの検証2027.cycles.conditional_logit import ConditionalLogit  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval  # noqa: E402
from 帯狙いの検証2027.cycles.decision_loader import DecisionLoader  # noqa: E402
from 帯狙いの検証2027.cycles.decision_set import DecisionSet  # noqa: E402
from 帯狙いの検証2027.cycles.horse_rows import horse_rows  # noqa: E402
from 帯狙いの検証2027.cycles.relearned_model_horses import RelearnedModelHorses  # noqa: E402

_FLOOR = 1e-12
_RATIO_BOUNDS = (0.2, 5.0)
#: 当てる期間の始まり（その前の全部で重みを決める）と終わり。
_TEST_STARTS = ("2026-01-01", "2026-04-01", "2026-07-01", "2026-10-01", "2027-01-01")
_COMBO_SPECS = {"市場だけ": ["市場"], "市場と比": ["市場", "比"], "市場と予想の Harville と比": ["市場", "Harville", "比"]}
_HORSE_SPECS = {"単勝だけ": ["市場"], "単勝と1着の比": ["市場", "1着の比"], "単勝と1着の比と3着以内の比": ["市場", "1着の比", "3着以内の比"]}
_FLOORS = (0.85, 1.0, 1.2)
_BANDS = ((100.0, 1000.0), (1000.0, 10000.0))


def main() -> None:
    folder = REPORTS / "発走前のオッズで学び直す"
    sets = {kind: DecisionLoader(RelearnedModelHorses(folder / "印の成績の予測", LATE, HORSES, folder, kind), LATE, CACHE).load() for kind in ("発走前", "確定")}
    text = ["# H06 材料のそろったモデルで数え直し（確定の市場に、予想の比を足して効くか）", "", "JV-Data 由来の値を含むため Git の対象外。", ""]
    for kind, decision in sets.items():
        combos = decision.combos
        text += [f"## {kind}のオッズで予測した行（{combos.race_count} レース。{combos.dates.min()}〜{combos.dates.max()}。除いた: {decision.dropped}）", ""]
        gains, values = _combo_tables(decision)
        text += ["### 3連単の組: 当たった組の対数の確率の、確定の3連単の市場そのままとの差（当てる期間の合計）", "", gains.to_markdown(index=False), "",
                 "### 3連単の組: 期待値（確率 × 確定オッズ）の下限ごとの当たり方（診断。確定オッズで選ぶ）", "", values.to_markdown(index=False), "",
                 "### 馬: 勝ち馬の対数の確率の、確定の単勝の市場そのままとの差", "", _horse_table(decision).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H06-材料のそろったモデルで数え直し.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(text))


def _combo_tables(decision: DecisionSet) -> tuple[pd.DataFrame, pd.DataFrame]:
    combos = decision.combos
    materials = {"市場": np.log(np.maximum(combos.q.astype(np.float64), _FLOOR)), "Harville": np.log(np.maximum(combos.hv.astype(np.float64), _FLOOR)),
                 "比": combos.lr.astype(np.float64)}
    race, winners = combos.race_of_row(), combos.payout > 0
    date = combos.dates[race]
    base = winner_log(combos, combos.q.astype(np.float64))
    tested = combos.dates >= np.datetime64(_TEST_STARTS[0])
    gains, values = [], []
    for name, names in _COMBO_SPECS.items():
        features = np.column_stack([materials[item] for item in names])
        probability, fitted = np.full(len(race), np.nan), []
        for first, last in zip(_TEST_STARTS[:-1], _TEST_STARTS[1:]):
            train, test = np.flatnonzero(date < np.datetime64(first)), np.flatnonzero((date >= np.datetime64(first)) & (date < np.datetime64(last)))
            weights = ConditionalLogit().fit(features[train], winners[train], _starts(race[train]), start=np.eye(len(names))[0])
            probability[test] = ConditionalLogit.probability(features[test], weights, _starts(race[test]))
            fitted.append(np.round(weights, 3).tolist())
        gain = (winner_log(combos, np.nan_to_num(probability, nan=1.0)) - base)[tested]
        known = np.isfinite(gain)
        gains.append({"材料": name, **_rounded(day_mean_interval(gain[known], combos.dates[tested][known])), "決めた重み": str(fitted)})
        values += _value_rows(name, combos, probability)
    return pd.DataFrame(gains), pd.DataFrame(values)


def _value_rows(name: str, combos, probability: np.ndarray) -> list[dict[str, object]]:
    odds, pay = combos.odds.astype(np.float64), combos.payout.astype(np.float64) / 100.0
    rows = []
    for low, high in _BANDS:
        for floor in _FLOORS:
            picked = np.isfinite(probability) & (probability * odds >= floor) & (odds >= low) & (odds < high)
            rows.append({"材料": name, "確定オッズ": f"{low:g}〜{high:g}倍", "期待値の下限": floor, "組の数": int(picked.sum()),
                         "当たりの見込み": round(float(probability[picked].sum()), 1), "当たり": int((picked & (pay > 0)).sum()),
                         "100円ずつの回収率": round(float(pay[picked].sum() / max(picked.sum(), 1)), 3)})
    return rows


def _horse_table(decision: DecisionSet) -> pd.DataFrame:
    horses = horse_rows(decision)
    materials = {"市場": np.log(horses["q_final"].to_numpy()),
                 "1着の比": np.log(np.clip(horses["model_win"] / horses["market_win"], *_RATIO_BOUNDS).to_numpy()),
                 "3着以内の比": np.log(np.clip(horses["model_top3"] / horses["market_top3"], *_RATIO_BOUNDS).to_numpy())}
    race, won, date = horses["race"].to_numpy(), horses["won"].to_numpy(), horses["date"].to_numpy()
    rows = []
    for name, names in _HORSE_SPECS.items():
        features = np.column_stack([materials[item] for item in names])
        probability, fitted = np.full(len(horses), np.nan), []
        for first, last in zip(_TEST_STARTS[:-1], _TEST_STARTS[1:]):
            train, test = np.flatnonzero(date < np.datetime64(first)), np.flatnonzero((date >= np.datetime64(first)) & (date < np.datetime64(last)))
            weights = ConditionalLogit().fit(features[train], won[train], _starts(race[train]), start=np.eye(len(names))[0])
            probability[test] = ConditionalLogit.probability(features[test], weights, _starts(race[test]))
            fitted.append(np.round(weights, 3).tolist())
        tested = np.isfinite(probability) & won
        gain = pd.Series(np.log(probability[tested]) - materials["市場"][tested], index=race[tested]).groupby(level=0).mean()
        days = pd.Series(date[tested], index=race[tested]).groupby(level=0).first()
        rows.append({"材料": name, **_rounded(day_mean_interval(gain.to_numpy(), days.to_numpy())), "決めた重み": str(fitted)})
    return pd.DataFrame(rows)


def _starts(race: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.append(True, race[1:] != race[:-1]))


def _rounded(row: dict[str, float]) -> dict[str, float]:
    return {key: round(value, 5) if isinstance(value, float) else value for key, value in row.items()}


if __name__ == "__main__":
    main()
