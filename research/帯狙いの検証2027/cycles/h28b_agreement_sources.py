"""入口 H28 の続き（E7）: 5つ一致の馬の倍率を、どの材料が押し上げているかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h28b_agreement_sources.py

- 系統のモデルごとの、材料ごとの寄与（``h27_family_variants.py`` がとっておく）を、5つ一致の馬と全部の馬で比べる。
- 寄与の大きい材料について、その材料の値が全部の馬の平均からどちらへどれだけ離れているか（散らばりの何倍か）も並べる。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H28-一致した馬を押し上げている材料.md``
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import OUT  # noqa: E402
from 帯狙いの検証2027.cycles.common_table import common_table  # noqa: E402
from 帯狙いの検証2027.cycles.h27_family_variants import BASE, contributions  # noqa: E402
from 帯狙いの検証2027.cycles.signal_families import FAMILIES, base_columns  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_horses import stacked_horses  # noqa: E402

VALUE_LINE = 1.1
_TOP, _BOTTOM = 8, 3
_KEYS = ["race_id", "no"]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    frame = stacked_horses()
    frame["group"] = (frame["ratio"] >= VALUE_LINE) & (frame["above"] == len(FAMILIES))
    horses, features, _ = common_table()
    values = pd.concat([horses[_KEYS], features.reset_index(drop=True)], axis=1)
    base = set(base_columns(list(features.columns)))
    text = ["# H28（E7）5つ一致の馬の倍率を押し上げている材料", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            "寄与 = その材料がモデルの倍率の対数を動かした分（5つ一致の馬の平均 − 全部の馬の平均）。値のずれ = その材料の値の平均が、全部の馬の平均から散らばりの何倍離れているか。", ""]
    for period in ("探す", "確かめる"):
        part = frame.loc[frame["period"] == period, [*_KEYS, "group"]]
        text += [f"# 期間: {period}（5つ一致の馬 {int(part['group'].sum())}頭・全部の馬 {len(part)}頭）", ""]
        summary = []
        for family in (*FAMILIES, BASE):
            shares = part.merge(contributions(family), on=_KEYS, how="inner")
            rows, totals = _family_rows(shares, part.merge(values, on=_KEYS, how="inner"), base)
            summary.append({"系統": family, **totals})
            text += [f"## {family} のモデル", "", pd.DataFrame(rows).to_markdown(index=False), ""]
        text += ["## 基本の列と、その系統だけの列の寄与（5つ一致の馬の平均 − 全部の馬の平均）", "", pd.DataFrame(summary).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H28-一致した馬を押し上げている材料.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def _family_rows(shares: pd.DataFrame, values: pd.DataFrame, base: set[str]) -> tuple[list[dict[str, object]], dict[str, float]]:
    """（寄与の差の大きい材料の行, 基本の列と系統だけの列の寄与の合計）。"""
    names = [name for name in shares.columns if name not in (*_KEYS, "group", "基準")]
    group = shares["group"].to_numpy()
    gap = shares.loc[group, names].mean() - shares[names].mean()
    ordered = gap.sort_values(ascending=False)
    rows = []
    for name in [*ordered.index[:_TOP], *ordered.index[-_BOTTOM:]]:
        rows.append({"材料": name, "基本の列か": "基本" if name in base else "", "寄与の差": round(float(gap[name]), 4), "値のずれ": _shift(values, name)})
    totals = {"基本の列の寄与": round(float(gap[[name for name in names if name in base]].sum()), 4),
              "系統だけの列の寄与": round(float(gap[[name for name in names if name not in base]].sum()), 4), "合計": round(float(gap.sum()), 4)}
    return rows, totals


def _shift(values: pd.DataFrame, name: str) -> str:
    """5つ一致の馬の値の平均が、全部の馬の平均から散らばりの何倍離れているか（数の列だけ）。"""
    column = values[name]
    if str(column.dtype) in ("category", "object", "str", "string", "bool"):
        return ""
    numbers = column.to_numpy(dtype=float)
    spread = float(np.nanstd(numbers))
    if not spread > 0:
        return ""
    return f"{(float(np.nanmean(numbers[values['group'].to_numpy()])) - float(np.nanmean(numbers))) / spread:+.2f}"


if __name__ == "__main__":
    main()
