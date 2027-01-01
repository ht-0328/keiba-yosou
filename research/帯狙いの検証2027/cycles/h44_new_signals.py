"""入口 H44: 新しい材料の5系統（強さと対戦・馬場傾向・展開とコース・調教の比べ・時計）のモデルを今の 10個に足すと、重ねた点数の上積みが増えるかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h44_new_signals.py

- 先に ``h44_new_materials.py``・``h44_new_families.py`` を動かしておく。
- 主な指標は、5系統を全部足した形（20個）の、今の形（10個）との差（確かめる期間・勝ち馬の対数の確率）。重みは当てる年より前の年だけで決める。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H44-新しい材料の系統.md``
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))

from 帯狙いの検証2027.analysis.paths import CACHE, OUT  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval  # noqa: E402
from 帯狙いの検証2027.cycles.h27_family_variants import YEARS  # noqa: E402
from 帯狙いの検証2027.cycles.h29_finish_stages import T_COLUMNS  # noqa: E402
from 帯狙いの検証2027.cycles.h43_steadier_families import CURRENT, gain_row, race_gains, year_ratios  # noqa: E402
from 帯狙いの検証2027.cycles.h44_new_families import FOLDER, NEW_G_COLUMNS, NEW_T_COLUMNS, new_family_scores  # noqa: E402
from 帯狙いの検証2027.cycles.h44_new_materials import NEW_FAMILIES  # noqa: E402
from 帯狙いの検証2027.cycles.race_day_table import complete_races  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_horses import G_COLUMNS, period_names, variant_horses  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_score import stack_forward  # noqa: E402
from 帯狙いの検証2027.cycles.stage_forms import stage_form_gains  # noqa: E402

_PLAIN = [*G_COLUMNS, *T_COLUMNS]
ALL = "5系統を全部足した形"
#: 形の名前 → 重ねる列。
FORMS = {
    CURRENT: _PLAIN,
    ALL: [*_PLAIN, *NEW_G_COLUMNS, *NEW_T_COLUMNS],
    **{f"{family}だけ足した形": [*_PLAIN, f"g_{family}", f"t_{family}"] for family in NEW_FAMILIES},
    "新しい系統だけの形": [*NEW_G_COLUMNS, *NEW_T_COLUMNS],
}
_SEARCH, _CONFIRM = "探す", "確かめる"
_KEYS = ["race_id", "no"]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    frame = new_signal_horses()
    probabilities = {name: stack_forward(frame, columns).probability for name, columns in FORMS.items()}
    gains = race_gains(frame, probabilities)
    stages = stage_form_gains(frame, {CURRENT: FORMS[CURRENT], ALL: FORMS[ALL]})
    text = ["# H44 新しい材料の5系統（強さと対戦・馬場傾向・展開とコース・調教の比べ・時計）", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            "## 形ごとの上積み（勝ち馬の対数の確率の、確定の単勝の市場との差。レースごと）と、今の形との差", "", "主な指標は、確かめる期間の「5系統を全部足した形」の行。", "",
            pd.DataFrame([gain_row(gains[gains["period"] == period], period, name) for period in (_CONFIRM, _SEARCH) for name in FORMS]).to_markdown(index=False), "",
            "## 年ごとの上積み", "", gains.assign(年=gains["date"].dt.year).groupby("年")[list(FORMS)].mean().round(5).to_markdown(), "",
            "## 年ごとの 実際 ÷ 自分の見込み", "", year_ratios(frame, probabilities).to_markdown(), "",
            "## 段ごと（1着・2着・3着）の、全部足した形の今の形との差", "", pd.DataFrame(stage_rows(stages)).to_markdown(index=False), "",
            "## 新しい系統のモデルの木の数（年ごと）", "", tree_counts().to_markdown(), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H44-新しい材料の系統.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def new_signal_horses() -> pd.DataFrame:
    """今の系統のモデルと新しい系統のモデルの列を全部持つ馬の表（全部の列のそろったレースだけ。レース・馬番の順）。"""
    frame = variant_horses().merge(new_family_scores().drop(columns=["date"]), on=_KEYS, how="left")
    frame = complete_races(frame, ["q_final", *FORMS[ALL]])
    frame["year"] = frame["date"].dt.year
    return frame


def stage_rows(stages: dict[str, pd.DataFrame]) -> list[dict[str, object]]:
    rows = []
    for stage, table in stages.items():
        periods = period_names(table["date"])
        for period in (_CONFIRM, _SEARCH):
            part = table[periods == period]
            gap = day_mean_interval((part[ALL] - part[CURRENT]).to_numpy(), part["date"].to_numpy())
            rows.append({"段": stage, "期間": period, "レース": len(part), "今の形の上積み": round(float(part[CURRENT].mean()), 5), "全部足した形の上積み": round(float(part[ALL].mean()), 5),
                         "差": round(gap["平均"], 5), "90%の幅（下）": round(gap["90%の幅（下）"], 5), "90%の幅（上）": round(gap["90%の幅（上）"], 5), "片側のp": round(gap["片側のp"], 5)})
    return rows


def tree_counts() -> pd.DataFrame:
    """モデル × 年の木の数。"""
    return pd.DataFrame({year: json.loads((CACHE / FOLDER / f"{year}.json").read_text(encoding="utf-8")) for year in YEARS})


if __name__ == "__main__":
    main()
