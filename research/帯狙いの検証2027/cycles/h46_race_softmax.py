"""入口 H46: 読み違いのモデルをレースの中の softmax で学ぶと、重ねた点数の上積みが増えるかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h46_race_softmax.py

- 先に ``h46_softmax_families.py`` を動かしておく。
- 候補は2つ（1着用の5つを置き換える・今の 10個に足す）。探す期間の上積みで1つに決め、確かめる期間の今の形との差を主な指標にする。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H46-レースの中の比べで学ぶ.md``
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import CACHE, OUT  # noqa: E402
from 帯狙いの検証2027.cycles.h27_family_variants import YEARS  # noqa: E402
from 帯狙いの検証2027.cycles.h29_finish_stages import T_COLUMNS  # noqa: E402
from 帯狙いの検証2027.cycles.h43_steadier_families import CURRENT, gain_row, race_gains, year_ratios  # noqa: E402
from 帯狙いの検証2027.cycles.h46_softmax_families import FOLDER, X_COLUMNS, softmax_scores  # noqa: E402
from 帯狙いの検証2027.cycles.race_day_table import complete_races  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_horses import G_COLUMNS, variant_horses  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_score import stack_forward  # noqa: E402

#: 形の名前 → 重ねる列。先頭の2つのあとが候補（探す期間で1つに決める）。
FORMS = {
    CURRENT: [*G_COLUMNS, *T_COLUMNS],
    "1着用の5つを置き換える": [*X_COLUMNS, *T_COLUMNS],
    "今の 10個に足す": [*G_COLUMNS, *T_COLUMNS, *X_COLUMNS],
    "softmax 版の5つだけ": X_COLUMNS,
    "今の1着用の5つだけ": G_COLUMNS,
}
CANDIDATES = ("1着用の5つを置き換える", "今の 10個に足す")
_SEARCH, _CONFIRM = "探す", "確かめる"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    frame = variant_horses().merge(softmax_scores().drop(columns=["date"]), on=["race_id", "no"], how="left")
    frame = complete_races(frame, ["q_final", *FORMS["今の 10個に足す"]])
    frame["year"] = frame["date"].dt.year
    probabilities = {name: stack_forward(frame, columns).probability for name, columns in FORMS.items()}
    gains = race_gains(frame, probabilities)
    search = gains[gains["period"] == _SEARCH]
    chosen = max(CANDIDATES, key=lambda name: float(search[name].mean()))
    text = ["# H46 レースの中の softmax で学ぶ", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"探す期間の上積みで高いほうの候補: **{chosen}**（これを確かめる期間の主な指標にする）", "",
            "## 形ごとの上積み（勝ち馬の対数の確率の、確定の単勝の市場との差。レースごと）と、今の形との差", "",
            pd.DataFrame([gain_row(gains[gains["period"] == period], period, name) for period in (_CONFIRM, _SEARCH) for name in FORMS]).to_markdown(index=False), "",
            "## 年ごとの上積み", "", gains.assign(年=gains["date"].dt.year).groupby("年")[list(FORMS)].mean().round(5).to_markdown(), "",
            "## 年ごとの 実際 ÷ 自分の見込み", "", year_ratios(frame, probabilities).to_markdown(), "",
            "## softmax 版のモデルの木の数（年ごと）", "",
            pd.DataFrame({year: json.loads((CACHE / FOLDER / f"{year}.json").read_text(encoding="utf-8")) for year in YEARS}).to_markdown(), "",
            "## 点数の散らばり（今の1着用と softmax 版）", "", frame[[*G_COLUMNS, *X_COLUMNS]].describe().loc[["std", "min", "max"]].round(3).T.to_markdown(), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H46-レースの中の比べで学ぶ.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


if __name__ == "__main__":
    main()
