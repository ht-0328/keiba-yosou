"""入口 H43: 系統のモデルの学び方を変えると、重ねた点数の上積みが増え、年ごとの見込みのずれが小さくなるかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h43_steadier_families.py

- 先に ``h43_retrained_families.py`` を3つの版（長い木・低い学習率・別のライブラリ）で動かしておく。
- 候補は、探す期間（2021〜2024年）の上積みで1つに決める。主な指標は、決めた候補の、今の形（1着用の5つ ＋ 3着以内用の5つ）との差（確かめる期間・勝ち馬の対数の確率）。
- 重みは、当てる年より前の年だけで決める（``stack_forward``）。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H43-系統のモデルの学び方を変える.md``
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import CACHE, OUT  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval  # noqa: E402
from 帯狙いの検証2027.cycles.h27_family_variants import YEARS  # noqa: E402
from 帯狙いの検証2027.cycles.h29_finish_stages import T_COLUMNS  # noqa: E402
from 帯狙いの検証2027.cycles.h43_retrained_families import FOLDER, LONG, OTHER, SLOW, retrained, tree_counts  # noqa: E402
from 帯狙いの検証2027.cycles.race_day_table import complete_races  # noqa: E402
from 帯狙いの検証2027.cycles.race_signals import race_table  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_horses import G_COLUMNS, period_names, variant_horses  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_score import stack_forward  # noqa: E402

_PLAIN = [*G_COLUMNS, *T_COLUMNS]
_CURRENT = "今の形（1着用の5つ＋3着以内用の5つ）"
#: 候補の名前 → 重ねる列（頭の文字: s = ならした・l = 低い学習率・c = 別のライブラリ・m = 今の版と別のライブラリの平均）。
CANDIDATES = {
    _CURRENT: _PLAIN,
    "止めどきをならす": [f"s{name}" for name in _PLAIN],
    "学習率を 1/3 にする": [f"l{name}" for name in _PLAIN],
    "別のライブラリに置き換える": [f"c{name}" for name in _PLAIN],
    "今の版と別のライブラリの平均": [f"m{name}" for name in _PLAIN],
}
_SEARCH, _CONFIRM = "探す", "確かめる"
_KEYS = ["race_id", "no"]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    frame, replay_gap = candidate_horses()
    probabilities = {name: stack_forward(frame, columns).probability for name, columns in CANDIDATES.items()}
    gains = race_gains(frame, probabilities)
    search = gains[gains["period"] == _SEARCH]
    chosen = max((name for name in CANDIDATES if name != _CURRENT), key=lambda name: float(search[name].mean()))
    text = ["# H43 系統のモデルの学び方を変える（止めどきをならす・学習率・別のライブラリ）", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"探す期間の上積みでいちばん高い候補: **{chosen}**（これを確かめる期間の主な指標にする）", "",
            f"「長い木」で今の決まりの止めどきを再現した値と、とっておいた今の版（H27）との差の最大: {replay_gap:.6f}", "",
            "## 候補ごとの上積み（勝ち馬の対数の確率の、確定の単勝の市場との差。レースごと）と、今の形との差", "",
            pd.DataFrame([gain_row(gains[gains["period"] == period], period, name) for period in (_SEARCH, _CONFIRM) for name in CANDIDATES]).to_markdown(index=False), "",
            "## 年ごとの上積み", "", gains.assign(年=gains["date"].dt.year).groupby("年")[list(CANDIDATES)].mean().round(5).to_markdown(), "",
            "## 年ごとの 実際 ÷ 自分の見込み（1 なら見込みどおり。1 より小さい年は見込みが高すぎる）", "", year_ratios(frame, probabilities).to_markdown(), "",
            "## 年ごとの木の数（系統のモデルごと）", "", "今の決まり（前の年の1年分で止めどきを決める）", "",
            tree_counts().pivot(index="モデル", columns="年", values="今の決まり").to_markdown(), "", "ならした（その年までの止めどきの中央値）", "",
            tree_counts().pivot(index="モデル", columns="年", values="ならした").to_markdown(), "", "学習率を 1/3 にした版", "", other_counts(SLOW).to_markdown(), "",
            "別のライブラリの版", "", other_counts(OTHER).to_markdown(), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H43-系統のモデルの学び方を変える.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def candidate_horses() -> tuple[pd.DataFrame, float]:
    """候補の列を全部持つ馬の表（全部の列のそろったレースだけ）と、「長い木」で再現した今の形の値の、とっておいた値との差の最大。"""
    frame = variant_horses()
    long = retrained(LONG).drop(columns=["date"])
    replay = frame[[*_KEYS, *_PLAIN]].merge(long[[*_KEYS, *_PLAIN]], on=_KEYS, suffixes=("", "_再現"))
    gap = float(max(np.abs(replay[name] - replay[f"{name}_再現"]).max() for name in _PLAIN))
    frame = frame.merge(long[[*_KEYS, *[f"s{name}" for name in _PLAIN]]], on=_KEYS, how="left")
    for version, head in ((SLOW, "l"), (OTHER, "c")):
        part = retrained(version).drop(columns=["date"]).rename(columns={name: f"{head}{name}" for name in _PLAIN})
        frame = frame.merge(part, on=_KEYS, how="left")
    for name in _PLAIN:
        frame[f"m{name}"] = (frame[name] + frame[f"c{name}"]) / 2.0
    columns = sorted({column for columns in CANDIDATES.values() for column in columns})
    frame = complete_races(frame, ["q_final", *columns])
    frame["year"] = frame["date"].dt.year
    return frame, gap


def race_gains(frame: pd.DataFrame, probabilities: dict[str, np.ndarray]) -> pd.DataFrame:
    """レースごとの、候補ごとの上積み。列: race_id・date・period と候補の名前。"""
    won = frame["won"].to_numpy()
    table = frame.loc[won, ["race_id", "date"]].reset_index(drop=True)
    market = np.log(frame["q_final"].to_numpy()[won])
    for name, probability in probabilities.items():
        table[name] = np.log(probability[won]) - market
    table["period"] = period_names(table["date"])
    return table[table[_CURRENT].notna()].reset_index(drop=True)


def gain_row(part: pd.DataFrame, period: str, name: str) -> dict[str, object]:
    days = part["date"].to_numpy()
    gain = day_mean_interval(part[name].to_numpy(), days)
    gap = day_mean_interval((part[name] - part[_CURRENT]).to_numpy(), days)
    return {"期間": period, "候補": name, "レース": len(part), "上積み": round(gain["平均"], 5), "今の形との差": round(gap["平均"], 5),
            "90%の幅（下）": round(gap["90%の幅（下）"], 5), "90%の幅（上）": round(gap["90%の幅（上）"], 5), "片側のp": round(gap["片側のp"], 5)}


def year_ratios(frame: pd.DataFrame, probabilities: dict[str, np.ndarray]) -> pd.DataFrame:
    """年 × 候補の、実際の上積み ÷ 自分の見込みの上積み。"""
    columns = {}
    for name, probability in probabilities.items():
        sums = race_table(frame, probability).groupby("year")[["実際", "見込み"]].mean()
        columns[name] = (sums["実際"] / sums["見込み"]).round(2)
    return pd.DataFrame(columns)


def other_counts(version: str) -> pd.DataFrame:
    """版 ``version`` の、モデル × 年の木の数。"""
    counts = {year: {name: values["木の数"] for name, values in json.loads((CACHE / FOLDER / f"{version}_{year}.json").read_text(encoding="utf-8")).items()}
              for year in YEARS}
    return pd.DataFrame(counts)


if __name__ == "__main__":
    main()
