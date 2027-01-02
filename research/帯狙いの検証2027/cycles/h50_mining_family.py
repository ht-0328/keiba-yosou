"""入口 H50: JRA-VAN のマイニング予想（タイム型・対戦型）から作った系統のモデルを今の 10個に足すと、重ねた点数の上積みが増えるかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h50_mining_family.py

- マイニング予想の表（``cache/研究用の元データ/マイニング予想.parquet``。2026年12月13日までの行だけ）を先に作っておく。
- 系統のモデルは、基本の列 ＋ マイニングの列で、1着用 g_・3着以内用 t_ を年ごとに学ぶ（学び方・年の分け方は今の系統のモデルと同じ）。学んだ年は作り直さない。
- 主な指標は、マイニングの2つを足した形（12個）の、今の形（10個）との差（確かめる期間・勝ち馬の対数の確率）。重みは当てる年より前の年だけで決める。
出るもの（Git 対象外）: ``cache/H50-マイニング予想の系統のモデル/<年>.parquet``・``研究/H50-マイニング予想の系統.md``
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))

from 帯狙いの検証2027.analysis.paths import CACHE, OUT  # noqa: E402
from 帯狙いの検証2027.cycles.common_table import common_table  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval  # noqa: E402
from 帯狙いの検証2027.cycles.h27_family_variants import YEARS  # noqa: E402
from 帯狙いの検証2027.cycles.h29_finish_stages import T_COLUMNS  # noqa: E402
from 帯狙いの検証2027.cycles.h43_steadier_families import CURRENT, gain_row, race_gains, year_ratios  # noqa: E402
from 帯狙いの検証2027.cycles.h44_new_families import one_year  # noqa: E402
from 帯狙いの検証2027.cycles.mining_materials import COLUMNS, mining_materials  # noqa: E402
from 帯狙いの検証2027.cycles.race_day_table import complete_races  # noqa: E402
from 帯狙いの検証2027.cycles.residual_trainer import logit  # noqa: E402
from 帯狙いの検証2027.cycles.score_tail_check import tail_checks  # noqa: E402
from 帯狙いの検証2027.cycles.signal_families import base_columns  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_horses import G_COLUMNS, period_names, variant_horses  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_score import stack_forward  # noqa: E402
from 帯狙いの検証2027.cycles.stage_forms import stage_form_gains  # noqa: E402

FOLDER = "H50-マイニング予想の系統のモデル"
FAMILY = "マイニング"
ADDED = "マイニングを足した形"
_PLAIN = [*G_COLUMNS, *T_COLUMNS]
_NEW = [f"g_{FAMILY}", f"t_{FAMILY}"]
#: 形の名前 → 重ねる列。
FORMS = {CURRENT: _PLAIN, ADDED: [*_PLAIN, *_NEW], "マイニングだけの形": _NEW}
_SEARCH, _CONFIRM = "探す", "確かめる"
_KEYS = ["race_id", "no"]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    learn()
    frame = mining_horses()
    probabilities = {name: stack_forward(frame, columns).probability for name, columns in FORMS.items()}
    gains = race_gains(frame, probabilities)
    stages = stage_form_gains(frame, {CURRENT: FORMS[CURRENT], ADDED: FORMS[ADDED]})
    text = ["# H50 マイニング予想の系統（タイム型・対戦型）", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            "## 形ごとの上積み（勝ち馬の対数の確率の、確定の単勝の市場との差。レースごと）と、今の形との差", "", "主な指標は、確かめる期間の「マイニングを足した形」の行。", "",
            pd.DataFrame([gain_row(gains[gains["period"] == period], period, name) for period in (_CONFIRM, _SEARCH) for name in FORMS]).to_markdown(index=False), "",
            "## 年ごとの上積み", "", gains.assign(年=gains["date"].dt.year).groupby("年")[list(FORMS)].mean().round(5).to_markdown(), "",
            "## 年ごとの 実際 ÷ 自分の見込み", "", year_ratios(frame, probabilities).to_markdown(), "",
            "## 段ごと（1着・2着・3着）の、足した形の今の形との差", "", pd.DataFrame(stage_rows(stages)).to_markdown(index=False), "",
            "## 点数の両端の見張り（年ごと・両端。要確認の数）", "", tails(frame).to_markdown(index=False), "",
            "## 系統のモデルの木の数（年ごと）", "", pd.DataFrame({year: json.loads((CACHE / FOLDER / f"{year}.json").read_text(encoding="utf-8")) for year in YEARS}).to_markdown(), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H50-マイニング予想の系統.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def learn() -> None:
    """まだ無い年の、マイニングの系統のモデル（1着用・3着以内用）を学んで保存する。"""
    folder = CACHE / FOLDER
    missing = [year for year in YEARS if not (folder / f"{year}.parquet").exists()]
    if not missing:
        return
    horses, features, _ = common_table()
    materials = mining_materials(horses)
    base = features[base_columns(list(features.columns))].reset_index(drop=True)
    folder.mkdir(parents=True, exist_ok=True)
    for year in missing:
        one_year(horses, base, materials, year, folder, {FAMILY: COLUMNS})


def mining_horses() -> pd.DataFrame:
    """今の系統のモデルとマイニングの系統のモデルの列を持つ馬の表（全部の列のそろったレースだけ）。"""
    scores = pd.concat([pd.read_parquet(CACHE / FOLDER / f"{year}.parquet") for year in YEARS], ignore_index=True)
    frame = variant_horses().merge(scores.drop(columns=["date"]), on=_KEYS, how="left")
    frame = complete_races(frame, ["q_final", *FORMS[ADDED]])
    frame["year"] = frame["date"].dt.year
    return frame


def stage_rows(stages: dict[str, pd.DataFrame]) -> list[dict[str, object]]:
    rows = []
    for stage, table in stages.items():
        periods = period_names(table["date"])
        for period in (_CONFIRM, _SEARCH):
            part = table[periods == period]
            gap = day_mean_interval((part[ADDED] - part[CURRENT]).to_numpy(), part["date"].to_numpy())
            rows.append({"段": stage, "期間": period, "レース": len(part), "今の形の上積み": round(float(part[CURRENT].mean()), 5), "足した形の上積み": round(float(part[ADDED].mean()), 5),
                         "差": round(gap["平均"], 5), "90%の幅（下）": round(gap["90%の幅（下）"], 5), "90%の幅（上）": round(gap["90%の幅（上）"], 5), "片側のp": round(gap["片側のp"], 5)})
    return rows


def tails(frame: pd.DataFrame) -> pd.DataFrame:
    """マイニングの系統のモデルの点数が、結果を知っている形になっていないかの見張り。"""
    rows = []
    for column, actual, start in ((_NEW[0], frame["won"], frame["q_final"]), (_NEW[1], frame["placed"], frame["top3_final"])):
        known = start.notna().to_numpy()
        checks = tail_checks(frame.loc[known, column].to_numpy(), actual[known].to_numpy(), start[known].to_numpy(), frame.loc[known, "year"].to_numpy())
        rows.append({"列": column, "見た組": len(checks), "要確認": int(checks["要確認"].sum()), "いちばん小さい確率": float(checks["点数より極端な確率"].min())})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
