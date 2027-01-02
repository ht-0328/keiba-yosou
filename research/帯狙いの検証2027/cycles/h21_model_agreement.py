"""入口 H21: 材料の系統を分けて作った別々のモデルが同じ向きを向いた馬は、よく当たるかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h21_model_agreement.py

先に ``walk_forward_multipliers.py`` を動かしておく。一致の度合い = 5つの系統のモデルのうち、全部の材料のモデルと同じ向き（市場より上か下か）を向いた数 ÷ 5。
確率 ∝ 確定の単勝^a × exp(b × 倍率の対数 + c × 倍率の対数 × (一致の度合い − 0.5))。重みは前の年までで決める。
「展開」の系統は確定オッズを間接的に含む（``walk_forward_multipliers.py`` の注意）。混ざりの無い材料での数え直しは ``h24_stacked_common.py``。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H21-別々のモデルの一致.md`` と、馬ごとの点数（``cache/H21-一致を入れた倍率.parquet``。
列 e_agree は登録した形、e_stack は5つの系統を並べた形の、市場に足す点数）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import CACHE, OUT  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval, day_ratio_interval  # noqa: E402
from 帯狙いの検証2027.cycles.forward_weights import forward_fit  # noqa: E402
from 帯狙いの検証2027.cycles.h19_divergence_and_gain import TEST_YEARS  # noqa: E402
from 帯狙いの検証2027.cycles.race_signals import race_table, scored_horses  # noqa: E402
from 帯狙いの検証2027.cycles.signal_families import FAMILIES  # noqa: E402

_VALUE_LINE = 1.1


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    columns = [f"g_{family}" for family in FAMILIES]
    frame = scored_horses(CACHE, ["g_全部", *columns])
    g, parts = frame["g_全部"].to_numpy(), frame[columns].to_numpy()
    market = np.log(frame["q_final"].to_numpy())
    agreement = (np.sign(parts) == np.sign(g)[:, None]).mean(axis=1)
    won, race_ids, years = frame["won"].to_numpy(), frame["race_id"].to_numpy(), frame["year"].to_numpy()
    forms = {
        "倍率だけ（比べる相手）": np.column_stack([market, g]),
        "倍率 ＋ 倍率 × 一致の度合い（登録した形）": np.column_stack([market, g, g * (agreement - 0.5)]),
        "5つの系統の倍率を並べる（診断）": np.column_stack([market, parts]),
        "倍率 ＋ 5つの系統の倍率（診断）": np.column_stack([market, g, parts]),
    }
    results = {name: forward_fit(features, won, race_ids, years, TEST_YEARS) for name, features in forms.items()}
    tables = {name: race_table(frame, result.probability) for name, result in results.items()}
    base_name, main_name, stack_name = list(forms)[:3]
    base = tables[base_name]
    rows = [{"形": name, "市場との差": round(float(table["実際"].mean()), 5),
             **_rounded(day_mean_interval(table["実際"].to_numpy() - base["実際"].to_numpy(), table["date"].to_numpy())),
             "決めた重み（最後の年）": str([round(float(value), 2) for value in results[name].weights[TEST_YEARS[-1]]])} for name, table in tables.items() if name != base_name]
    frame.assign(e_agree=results[main_name].extra, e_stack=results[stack_name].extra).loc[
        np.isfinite(results[main_name].extra), ["race_id", "date", "no", "e_agree", "e_stack"]].to_parquet(CACHE / "H21-一致を入れた倍率.parquet", index=False)
    text = ["# H21 材料の系統を分けて作った別々のモデルが一致したときの成績", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"当てたレース: {len(base)}。倍率だけの形の、市場との差: {round(float(base['実際'].mean()), 5)}。", "",
            "## 1. 倍率だけの形との差（勝ち馬の対数の確率。同じレースで比べる）", "", pd.DataFrame(rows).to_markdown(index=False), "",
            "## 1b. 年ごとの、市場との差（倍率だけ・登録した形・5つの系統を並べる形）", "", pd.DataFrame(_year_rows(tables, (base_name, main_name, stack_name))).to_markdown(index=False), "",
            "## 2. 系統ごとの倍率の、重なり方（相関）", "", frame[["g_全部", *columns]].corr().round(2).to_markdown(), "",
            "## 3. 系統ごとのモデルだけで作ったときの、市場との差", "", pd.DataFrame(_family_rows(frame, market, won, race_ids, years)).to_markdown(index=False), "",
            f"## 4. 合わせた確率 ÷ 市場 が {_VALUE_LINE} 以上の馬を、市場より上を向いた系統の数で分ける（確定オッズで 100円ずつ）", "",
            pd.DataFrame(_count_rows(frame, results[base_name].probability, parts)).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H21-別々のモデルの一致.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def _year_rows(tables: dict[str, pd.DataFrame], names: tuple[str, ...]) -> list[dict[str, object]]:
    rows = []
    for year in TEST_YEARS:
        row: dict[str, object] = {"年": year}
        for name in names:
            part = tables[name][tables[name]["year"] == year]
            interval = day_mean_interval(part["実際"].to_numpy(), part["date"].to_numpy())
            row[name] = f"{interval['平均']:.5f}（{interval['90%の幅（下）']:.5f}〜{interval['90%の幅（上）']:.5f}）"
        rows.append(row)
    return rows


def _family_rows(frame: pd.DataFrame, market: np.ndarray, won: np.ndarray, race_ids: np.ndarray, years: np.ndarray) -> list[dict[str, object]]:
    rows = []
    for family in ("全部", *FAMILIES):
        result = forward_fit(np.column_stack([market, frame[f"g_{family}"].to_numpy()]), won, race_ids, years, TEST_YEARS)
        table = race_table(frame, result.probability)
        rows.append({"モデル": family, **_rounded(day_mean_interval(table["実際"].to_numpy(), table["date"].to_numpy())),
                     "倍率の重み（最後の年）": round(float(result.weights[TEST_YEARS[-1]][1]), 2)})
    return rows


def _count_rows(frame: pd.DataFrame, probability: np.ndarray, parts: np.ndarray) -> list[dict[str, object]]:
    ratio = probability / frame["q_final"].to_numpy()
    above = (parts > 0).sum(axis=1)
    rows = []
    for count in range(parts.shape[1] + 1):
        chosen = frame[(ratio >= _VALUE_LINE) & (above == count)]
        if chosen.empty:
            continue
        pay = np.where(chosen["won"], chosen["final_odds"], 0.0)
        interval = day_ratio_interval(pay, np.ones(len(chosen)), chosen["date"].to_numpy())
        expected = float(chosen["q_final"].sum())
        rows.append({"上を向いた系統の数": count, "頭": len(chosen), "的中": int(chosen["won"].sum()), "市場の見込み": round(expected, 1),
                     "合わせた確率の見込み": round(float(probability[chosen.index].sum()), 1), "的中 ÷ 市場の見込み": round(float(chosen["won"].sum()) / max(expected, 1e-9), 3),
                     "回収率": round(interval["比"], 3), "90%の幅（下）": round(interval["90%の幅（下）"], 3), "90%の幅（上）": round(interval["90%の幅（上）"], 3)})
    return rows


def _rounded(interval: dict[str, float]) -> dict[str, float]:
    return {key: (value if key == "レース" else round(value, 5)) for key, value in interval.items()}


if __name__ == "__main__":
    main()
