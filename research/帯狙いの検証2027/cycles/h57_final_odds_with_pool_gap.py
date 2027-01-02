"""入口 H57: 確定の単勝のオッズの見立て（H48）に、発走 10分前の馬連・複勝の板と単勝の差を足すと、確定の市場にさらに近くなるかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h57_final_odds_with_pool_gap.py

- 表は H48 と同じ（発走 120・60・30・10分前の断面がそろったレース）に、H56 の2つの比（発走前の値）を付けたもの。
- 見立て ∝ 10分前の市場^w × exp(動き3つ + b4 × 馬連の比 + b5 × 複勝の比)。重みは、前の期間で、確定の市場との交差エントロピーで決める（H48 と同じ）。
- 主な指標は、レースごとの KL（確定 ‖ 見立て）が、H48 の「動き3つ」より小さくなった分の平均。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H57-確定のオッズの見立てに券種の食い違いを足す.md``
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import OUT  # noqa: E402
from 帯狙いの検証2027.cycles.common_table import pre_race_horses  # noqa: E402
from 帯狙いの検証2027.cycles.h07_odds_moves import snapshot_horses  # noqa: E402
from 帯狙いの検証2027.cycles.h48_final_odds_forecast import band_rows, forward_forecast, gain_row, value_rows  # noqa: E402
from 帯狙いの検証2027.cycles.h56_pre_race_quinella_place_gap import FINAL, PLACE, QUINELLA  # noqa: E402

_MOVES = ["120→60", "60→30", "30→10"]
#: 形の名前 → 材料（先頭は 10分前の市場の対数）。
SPECS = {"動き3つ（H48）": ["発走前", *_MOVES], "動き3つ ＋ 2つの比": ["発走前", *_MOVES, QUINELLA, PLACE], "2つの比だけ（動きなし）": ["発走前", QUINELLA, PLACE]}
BASE, MAIN = "動き3つ（H48）", "動き3つ ＋ 2つの比"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    horses = gap_snapshot_horses()
    materials = materials_of(horses)
    forecasts, weights = {}, {}
    for name, names in SPECS.items():
        forecasts[name], weights[name] = forward_forecast(horses, np.column_stack([materials[item] for item in names]))
    tested = np.isfinite(forecasts[MAIN])
    horses, forecasts = horses[tested].reset_index(drop=True), {name: value[tested] for name, value in forecasts.items()}
    horses["rank10"] = horses.groupby("race")["q10"].rank(ascending=False, method="first")
    text = ["# H57 確定の単勝のオッズの見立てに、券種どうしの食い違いを足す", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"当てたレース: {horses['race'].nunique()}（{horses['date'].min():%Y-%m-%d}〜{horses['date'].max():%Y-%m-%d}）。", "",
            "## 主な指標: KL（確定 ‖ 見立て）が、比べる相手より小さくなった分（レースごとの平均。正なら確定に近い）", "",
            pd.DataFrame([gain_row(horses, forecasts[MAIN], forecasts[BASE], MAIN, BASE)]
                         + [gain_row(horses, forecasts[name], horses["q10"].to_numpy(), name, "10分前そのまま") for name in SPECS]).to_markdown(index=False), "",
            "## 決めた重み（期間ごと。先頭は 10分前の市場の指数）", "", pd.DataFrame({name: [str(np.round(value, 3).tolist()) for value in values] for name, values in weights.items()}).to_markdown(), "",
            "## 人気の帯ごと（10分前の人気）: 確定との食い違いの大きさ（|log(確定 ÷ 見立て)| の平均）", "",
            *[line for name in (BASE, MAIN) for line in (f"### {name}", "", pd.DataFrame(band_rows(horses, forecasts[name])).to_markdown(index=False), "")],
            "## 期待値（予想の1着の確率 × 0.8 ÷ 市場の確率）が 1.0 以上の馬: 確定でも 1.0 以上に残る割合", "",
            *[line for name in (BASE, MAIN) for line in (f"### {name}", "", pd.DataFrame(value_rows(horses, forecasts[name])).to_markdown(index=False), "")]]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H57-確定のオッズの見立てに券種の食い違いを足す.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text))


def gap_snapshot_horses() -> pd.DataFrame:
    """断面のそろったレースの馬の表（``snapshot_horses``）に、発走前の2つの比を付ける。比が全部の馬にあり、発走前の値のあるレースだけ。"""
    horses = snapshot_horses()
    ratios = pre_race_horses([QUINELLA, PLACE])[["race_id", "no", QUINELLA, PLACE, QUINELLA + FINAL]]
    horses = horses.merge(ratios, on=["race_id", "no"], how="left")
    known = horses[[QUINELLA, PLACE]].notna().all(axis=1)
    differs = ~np.isclose(horses[QUINELLA].to_numpy(), horses[QUINELLA + FINAL].to_numpy(), equal_nan=True)
    by_race = pd.DataFrame({"known": known, "differs": differs}).groupby(horses["race"].to_numpy(), sort=False)
    keep = by_race["known"].transform("all").to_numpy() & by_race["differs"].transform("any").to_numpy()
    return horses[keep].reset_index(drop=True)


def materials_of(horses: pd.DataFrame) -> dict[str, np.ndarray]:
    return {"発走前": np.log(horses["q10"].to_numpy()), "120→60": np.log(horses["q60"] / horses["q120"]).to_numpy(), "60→30": np.log(horses["q30"] / horses["q60"]).to_numpy(),
            "30→10": np.log(horses["q10"] / horses["q30"]).to_numpy(), QUINELLA: horses[QUINELLA].to_numpy(), PLACE: horses[PLACE].to_numpy()}


if __name__ == "__main__":
    main()
