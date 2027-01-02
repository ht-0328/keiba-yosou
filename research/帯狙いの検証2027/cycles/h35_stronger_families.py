"""入口 H35: 系統のモデルの作り方・重ね方を変えると、重ねた点数の上積みが増えるかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h35_stronger_families.py

- 先に ``h27_family_variants.py`` を動かしておく（系統のモデルの別の版）。ここでは学び直さず、とっておいた版を重ねる。
- 候補は、探す期間（2021〜2024年）の上積みで1つに決める。主な指標は、決めた形の、今の形（H24）との差（確かめる期間・勝ち馬の対数の確率）。
- 重みは、当てる年より前の年だけで決める（``stack_forward``）。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H35-系統のモデルを強くする.md``
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import OUT  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval  # noqa: E402
from 帯狙いの検証2027.cycles.h27_family_variants import BASE  # noqa: E402
from 帯狙いの検証2027.cycles.h29_finish_stages import T_COLUMNS  # noqa: E402
from 帯狙いの検証2027.cycles.race_day_table import complete_races  # noqa: E402
from 帯狙いの検証2027.cycles.signal_families import FAMILIES  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_horses import G_COLUMNS, period_names, variant_horses  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_score import stack_forward  # noqa: E402

_CURRENT = "今の形（1着用の5つ）"
_HALF = [f"h_{family}" for family in FAMILIES]
_LAG = [f"lag_{family}" for family in FAMILIES]
#: 候補の名前 → 重ねる列。
CANDIDATES = {
    _CURRENT: G_COLUMNS,
    "半分ずつのモデルの平均": _HALF,
    "基本の列を分けた6つ": [*[f"o_{family}" for family in FAMILIES], f"g_{BASE}"],
    "3着以内用のモデルを足す": [*G_COLUMNS, *T_COLUMNS],
    "前の年のモデルを足す": [*G_COLUMNS, *_LAG],
    "半分ずつの平均と3着以内用": [*_HALF, *T_COLUMNS],
}
_SEARCH, _CONFIRM = "探す", "確かめる"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    gains = race_gains(candidate_horses())
    search = gains[gains["period"] == _SEARCH]
    chosen = max((name for name in CANDIDATES if name != _CURRENT), key=lambda name: float(search[name].mean()))
    text = ["# H35 系統のモデルを強くする（とっておいた別の版を重ねる）", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"探す期間の上積みでいちばん高い候補: **{chosen}**（これを確かめる期間の主な指標にする）", "",
            "## 候補ごとの上積み（勝ち馬の対数の確率の、確定の単勝の市場との差。レースごと）と、今の形との差", "",
            pd.DataFrame([gain_row(gains[gains["period"] == period], period, name) for period in (_SEARCH, _CONFIRM) for name in CANDIDATES]).to_markdown(index=False), "",
            "## 年ごとの上積み", "", gains.assign(年=gains["date"].dt.year).groupby("年")[list(CANDIDATES)].mean().round(5).to_markdown(), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H35-系統のモデルを強くする.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def candidate_horses() -> pd.DataFrame:
    """候補の列を全部持つ馬の表（全部の列のそろったレースだけ）。前の年の版が無い最初の年は 0 を入れる（重みが付かない）。"""
    frame = variant_horses()
    for family in FAMILIES:
        frame[f"h_{family}"] = (frame[f"a_{family}"] + frame[f"b_{family}"]) / 2.0
    first_year = frame["date"].dt.year == frame["date"].dt.year.min()
    frame.loc[first_year, _LAG] = frame.loc[first_year, _LAG].fillna(0.0)
    columns = sorted({column for columns in CANDIDATES.values() for column in columns})
    return complete_races(frame, ["q_final", *columns])


def race_gains(frame: pd.DataFrame) -> pd.DataFrame:
    """レースごとの、候補ごとの上積み。列: race_id・date・period と候補の名前。"""
    won = frame["won"].to_numpy()
    table = frame.loc[won, ["race_id", "date"]].reset_index(drop=True)
    market = np.log(frame["q_final"].to_numpy()[won])
    for name, columns in CANDIDATES.items():
        table[name] = np.log(stack_forward(frame, columns).probability[won]) - market
        print(name, "done", flush=True)
    table["period"] = period_names(table["date"])
    return table[table[_CURRENT].notna()].reset_index(drop=True)


def gain_row(part: pd.DataFrame, period: str, name: str) -> dict[str, object]:
    days = part["date"].to_numpy()
    gain = day_mean_interval(part[name].to_numpy(), days)
    gap = day_mean_interval((part[name] - part[_CURRENT]).to_numpy(), days)
    return {"期間": period, "候補": name, "レース": len(part), "上積み": round(gain["平均"], 5), "今の形との差": round(gap["平均"], 5),
            "90%の幅（下）": round(gap["90%の幅（下）"], 5), "90%の幅（上）": round(gap["90%の幅（上）"], 5), "片側のp": round(gap["片側のp"], 5)}


if __name__ == "__main__":
    main()
