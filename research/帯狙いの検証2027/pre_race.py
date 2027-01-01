"""入口④: 発走前の期間（2026年10〜12月）で、発走10分前のオッズで選んだ組が、確定の払戻でどうなったかを数える。元DB は読まない。

    uv run python research/帯狙いの検証2027/pre_race.py

組の確率は、当時の通知が保存した予想（発走前に作られたものだけ）と発走10分前の3連単の板から作る。重みは 2023〜2025年の平均で、この期間では決め直さない。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/発走前の確かめ.md``・``cache/発走前の組.npz``。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from 帯狙いの検証2027.analysis.blend_fitter import blend_probability  # noqa: E402
from 帯狙いの検証2027.analysis.blend_weights import BlendWeights  # noqa: E402
from 帯狙いの検証2027.analysis.calibration_cells import ODDS_EDGES, VALUE_EDGES, CalibrationCells  # noqa: E402
from 帯狙いの検証2027.analysis.obi_rules import OBI_YEN, RACE_BUDGET_YEN, VIRTUAL_MARGIN, obi_stake  # noqa: E402
from 帯狙いの検証2027.analysis.paths import FORECASTS, LATE, OUT  # noqa: E402
from 帯狙いの検証2027.analysis.pre_race_combos import PreRaceCombos  # noqa: E402
from 帯狙いの検証2027.analysis.virtual_replay import VirtualReplay  # noqa: E402

#: 帯に要る金額の余裕の候補。
_MARGINS = (1.0, 1.1, 1.25, 1.5)
_SUMS = ["組の数", "当たりの見込み", "当たり", "100円ずつの払戻（口）", "帯の金額の投資", "帯の金額の払戻"]


def main() -> None:
    combos, final, dropped = PreRaceCombos(LATE, FORECASTS).build()
    weights = BlendWeights(OUT / "重み.json").for_year(combos.year)
    blend = blend_probability(combos, weights)
    odds = combos.odds.astype(np.float64)
    text = ["# 発走前の確かめ（発走10分前のオッズで選び、確定の払戻で精算。3連単）", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"使えたレース: {combos.race_count}（{combos.dates.min()}〜{combos.dates.max()}）。除いたレース: {dropped or 'なし'}", "",
            f"重み（2023〜2025年の平均）: {np.round(weights, 4).tolist()}", ""]
    cells = pd.concat([CalibrationCells().count(combos, chance, source) for source, chance in
                       (("市", combos.q.astype(np.float64)), ("予", combos.hv.astype(np.float64)), ("合", blend))])
    cells["当たり÷見込み"] = (cells["当たり"] / cells["当たりの見込み"]).round(3)
    cells["100円ずつの回収率"] = (cells["100円ずつの払戻（口）"] / cells["組の数"]).round(3)
    text += ["## 1. オッズの帯 × 期待値の帯ごとの当たり方（10分前のオッズと期待値で分ける）", "", cells.drop(columns=["年"]).round(2).to_markdown(index=False), ""]
    text += ["## 2. 10分前から確定までのオッズの動き（確定 ÷ 10分前）", "", _drift(odds, final, blend).to_markdown(index=False), ""]
    text += ["## 3. 帯に要る金額で買った組が、確定の払戻で帯に届いたか（余裕ごと）", "", _margins(combos, final, blend).to_markdown(index=False), ""]
    later = BlendWeights(OUT / "重み.json").for_year(combos.year + 1)
    replay = VirtualReplay().table(combos, blend_probability(combos, later))
    text += [f"## 4. 仮想運用と同じ決まりを当てたとき（余裕 {VIRTUAL_MARGIN}・1レース 1万円・1日 2万円。買い方ごとに別の財布）", "",
             f"重みは仮想運用と同じ 2024〜2026年の平均 {np.round(later, 5).tolist()}（2026年の分は 9月までの結果で推定したので、この期間の結果は入っていない）。"
             "余裕はこの期間の結果を見て決めたので、この表は未使用の期間の評価ではない。", "", replay.to_markdown(index=False), ""]
    (OUT / "発走前の確かめ.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text))


def _drift(odds: np.ndarray, final: np.ndarray, blend: np.ndarray) -> pd.DataFrame:
    """10分前のオッズの帯 × 合わせた確率の期待値の帯ごとに、確定 ÷ 10分前 の比の分布。"""
    known = final > 0
    frame = pd.DataFrame({
        "10分前のオッズの帯": pd.cut(odds[known], ODDS_EDGES, right=False),
        "期待値の帯（合）": pd.cut((blend * odds)[known], VALUE_EDGES, right=False),
        "比": final[known] / odds[known],
    })
    grouped = frame.groupby(["10分前のオッズの帯", "期待値の帯（合）"], observed=True)["比"]
    table = grouped.agg(組の数="size", 中央="median", 下から1割=lambda s: s.quantile(0.1), 下から25パーセント=lambda s: s.quantile(0.25),
                        二割以上下がった割合=lambda s: (s < 0.8).mean()).round(3)
    return table.reset_index().astype({"10分前のオッズの帯": str, "期待値の帯（合）": str})


def _margins(combos, final: np.ndarray, blend: np.ndarray) -> pd.DataFrame:
    """期待値の下限と余裕ごとに、帯に要る金額で全部買ったときの投資・払戻・当たり・帯に届いた当たり。"""
    odds = combos.odds.astype(np.float64)
    pay = combos.payout.astype(np.float64) / 100.0
    rows = []
    for floor in (1.0, 1.2, 1.5):
        for low, high in ((100.0, 1000.0), (1000.0, 10000.0), (100.0, 10000.0)):
            for margin in _MARGINS:
                stake = obi_stake(odds, margin)
                picked = (blend * odds >= floor) & (odds >= low) & (odds < high) & (stake <= RACE_BUDGET_YEN)
                back = stake * pay
                rows.append({
                    "期待値の下限（合）": floor, "10分前のオッズ": f"{low:g}〜{high:g}倍", "余裕": margin, "組の数": int(picked.sum()),
                    "1レースあたりの組": round(picked.sum() / combos.race_count, 1), "当たりの見込み": round(float(blend[picked].sum()), 2),
                    "当たり": int((picked & (pay > 0)).sum()), "帯に届いた当たり": int((picked & (back >= OBI_YEN)).sum()),
                    "投資": int(stake[picked].sum()), "払戻": int(back[picked].sum()),
                    "回収率": round(back[picked].sum() / stake[picked].sum(), 3) if picked.any() else float("nan"),
                    "100円ずつの回収率": round(pay[picked].sum() / picked.sum(), 3) if picked.any() else float("nan"),
                })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
