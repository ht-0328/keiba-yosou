"""入口 H54: 今の点数の上積みが大きい条件・小さい条件は、年をまたいでくり返すかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h54_recurring_conditions.py

- 上積み = 勝ち馬の対数の確率（今の形: 1着用5 ＋ 3着以内用5 を重ねた確率。重みは前の年まで）の、確定の単勝の市場との差。
- 区分（7つの切り口・27区分。``race_cells.py``）ごとに、探す期間（2021〜2024年）と確かめる期間（2025年1月〜2026年9月）の上積みを出す。
- 主な指標は、区分ごとの上積み（その期間の全体の平均を引いたもの）の、2つの期間の相関（重みは区分のレースの数）。開催日ごとの引き直しで幅と p を出す。
出るもの（Git 対象外）: ``研究/H54-読み違いがくり返す条件.md``
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))

from 帯狙いの検証2027.analysis.paths import OUT  # noqa: E402
from 帯狙いの検証2027.cycles.common_table import common_table  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval, day_ratio_interval  # noqa: E402
from 帯狙いの検証2027.cycles.h29_finish_stages import T_COLUMNS  # noqa: E402
from 帯狙いの検証2027.cycles.h36_regular_forecast import STAGE_FORM, form_probabilities, regular_horses  # noqa: E402
from 帯狙いの検証2027.cycles.h43_steadier_families import CURRENT, race_gains  # noqa: E402
from 帯狙いの検証2027.cycles.race_cells import CELLS, race_cells  # noqa: E402
from 帯狙いの検証2027.cycles.race_day_table import complete_races  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_horses import G_COLUMNS, variant_horses  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_score import stack_forward  # noqa: E402

_SEARCH, _CONFIRM = "探す", "確かめる"
_DRAWS, _SEED = 4000, 20270102
_THIRD = 9          # 27区分の 3分の1
#: 通常予想の ◎ を数える期間の最初の日（重みを決めた期間の後）。
_REGULAR_FIRST = pd.Timestamp("2026-01-01")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    races = all_races()
    table = races[races["period"].isin([_SEARCH, _CONFIRM])].reset_index(drop=True)
    cells = cell_gains(table)
    found = correlation(table)
    third = thirds(table, cells)
    text = ["# H54 読み違いがくり返す条件", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"レース: 探す {int((table['period'] == _SEARCH).sum()):,}・確かめる {int((table['period'] == _CONFIRM).sum()):,}。全体の上積み: 探す {table.loc[table['period'] == _SEARCH, 'gain'].mean():.5f}・確かめる {table.loc[table['period'] == _CONFIRM, 'gain'].mean():.5f}", "",
            "## 主な指標: 区分ごとの上積みの、探す期間と確かめる期間の相関", "", pd.DataFrame([found]).to_markdown(index=False), "",
            "## 探す期間の上位・下位 3分の1 の区分の、確かめる期間の上積み（区分に1つでも入るレース）", "", pd.DataFrame(third).to_markdown(index=False), "",
            "## 通常予想（今の予想 ＋ 1着の段の点数）のいちばん確率の高い馬: 下位 3分の1 の区分に2つ以上入るレースを除いたとき（2026年1月〜12月13日）", "",
            pd.DataFrame(regular_rows(races, cells)).to_markdown(index=False), "",
            "## 区分ごとの上積み（全体の平均との差）と年ごとの符号", "", cells.to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H54-読み違いがくり返す条件.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def all_races() -> pd.DataFrame:
    """1行1レース: race_id・date・period・year・gain（今の形の上積み）と、切り口ごとの区分。点数のある全部の期間。"""
    frame = complete_races(variant_horses(), ["q_final", *G_COLUMNS, *T_COLUMNS])
    frame["year"] = frame["date"].dt.year
    gains = race_gains(frame, {CURRENT: stack_forward(frame, [*G_COLUMNS, *T_COLUMNS]).probability}).rename(columns={CURRENT: "gain"})
    horses, features, _ = common_table()
    going = pd.DataFrame({"race_id": horses["race_id"].to_numpy(), "馬場状態": features["馬場状態"].to_numpy()}).drop_duplicates("race_id")
    races = frame.groupby("race_id", sort=False).agg(date=("date", "first"), class_order=("class_order", "first"), 出走頭数=("出走頭数", "first"), 距離=("距離", "first"),
                                                     芝ダ=("芝ダ", "first"), top_q=("q_final", "max")).reset_index().merge(going, on="race_id", how="left")
    table = gains.merge(race_cells(races).drop(columns=["date"]), on="race_id", how="left")
    table["year"] = table["date"].dt.year
    return table


def cell_means(table: pd.DataFrame) -> pd.DataFrame:
    """区分ごとの、期間ごとのレースの数と、上積みの全体の平均との差。"""
    rows = []
    overall = table.groupby("period")["gain"].mean()
    for cut, names in CELLS.items():
        for name in names:
            part = table[table[cut] == name]
            row = {"切り口": cut, "区分": name}
            for period in (_SEARCH, _CONFIRM):
                some = part[part["period"] == period]
                row[f"{period}のレース"] = len(some)
                row[f"{period}の差"] = float(some["gain"].mean() - overall[period]) if len(some) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def cell_gains(table: pd.DataFrame) -> pd.DataFrame:
    cells = cell_means(table)
    signs = []
    for _, row in cells.iterrows():
        part = table[table[row["切り口"]] == row["区分"]]
        by_year = part.groupby("year")["gain"].mean() - table.groupby("year")["gain"].mean()
        signs.append(" ".join(f"{year % 100}:{'＋' if value > 0 else '−'}" for year, value in by_year.dropna().items()))
    return cells.assign(年ごとの符号=signs).round(5)


def weighted_correlation(cells: pd.DataFrame) -> float:
    known = cells.dropna(subset=[f"{_SEARCH}の差", f"{_CONFIRM}の差"])
    weight = (known[f"{_SEARCH}のレース"] + known[f"{_CONFIRM}のレース"]).to_numpy(dtype=float)
    x, y = known[f"{_SEARCH}の差"].to_numpy(), known[f"{_CONFIRM}の差"].to_numpy()
    x, y = x - np.average(x, weights=weight), y - np.average(y, weights=weight)
    return float(np.sum(weight * x * y) / np.sqrt(np.sum(weight * x * x) * np.sum(weight * y * y)))


def correlation(table: pd.DataFrame) -> dict[str, object]:
    """相関と、開催日ごとに引き直した幅・0 以下になった引き直しの割合（片側の p 値）。"""
    rng = np.random.default_rng(_SEED)
    sums = {period: day_sums(table[table["period"] == period]) for period in (_SEARCH, _CONFIRM)}
    draws = np.array([drawn_correlation({period: some[rng.integers(0, len(some), size=len(some))].sum(axis=0) for period, some in sums.items()}) for _ in range(_DRAWS)])
    return {"相関": round(weighted_correlation(cell_means(table)), 4), "90%の幅（下）": round(float(np.percentile(draws, 5)), 4), "90%の幅（上）": round(float(np.percentile(draws, 95)), 4),
            "片側のp": round(float(max((draws <= 0).mean(), 1.0 / _DRAWS)), 5), "区分": sum(len(names) for names in CELLS.values())}


def day_sums(part: pd.DataFrame) -> np.ndarray:
    """開催日ごとの（全体のレースの数・全体の上積みの合計・区分ごとのレースの数・区分ごとの上積みの合計）。形は（日, 2 + 2 × 区分）。"""
    masks = np.column_stack([(part[cut] == name).to_numpy() for cut, names in CELLS.items() for name in names]).astype(float)
    gain = part["gain"].to_numpy()
    rows = np.column_stack([np.ones(len(part)), gain, masks, masks * gain[:, None]])
    return pd.DataFrame(rows).groupby(part["date"].to_numpy()).sum().to_numpy()


def drawn_correlation(total: dict[str, np.ndarray]) -> float:
    """引き直した開催日の合計から、区分ごとの差の相関を出す。"""
    count = (total[_SEARCH].size - 2) // 2
    differences, weight = {}, np.zeros(count)
    for period, values in total.items():
        races, gains = values[2:2 + count], values[2 + count:]
        differences[period] = gains / np.maximum(races, 1.0) - values[1] / values[0]
        weight += races
    x, y = differences[_SEARCH] - np.average(differences[_SEARCH], weights=weight), differences[_CONFIRM] - np.average(differences[_CONFIRM], weights=weight)
    return float(np.sum(weight * x * y) / np.sqrt(np.sum(weight * x * x) * np.sum(weight * y * y)))


def thirds(table: pd.DataFrame, cells: pd.DataFrame) -> list[dict[str, object]]:
    """探す期間の差の上位・下位の区分に入るレースの、確かめる期間の上積み（全体との差は、その区分に入らないレースとの比べ）。"""
    ranked = cells.sort_values(f"{_SEARCH}の差", ascending=False)
    confirm = table[table["period"] == _CONFIRM]
    rows = []
    for label, picked in (("上位 3分の1 の区分", ranked.head(_THIRD)), ("下位 3分の1 の区分", ranked.tail(_THIRD))):
        count = np.zeros(len(confirm), dtype=int)
        for _, row in picked.iterrows():
            count += (confirm[row["切り口"]] == row["区分"]).to_numpy().astype(int)
        for name, mask in ((f"{label}に2つ以上入るレース", count >= 2), (f"{label}に1つも入らないレース", count == 0)):
            part = confirm[mask]
            gain = day_mean_interval(part["gain"].to_numpy(), part["date"].to_numpy())
            rows.append({"レースの集まり": name, "区分": "・".join(picked["区分"]) if mask is not None and name.endswith("2つ以上入るレース") else "", "レース": len(part), "上積み": round(gain["平均"], 5),
                         "90%の幅（下）": round(gain["90%の幅（下）"], 5), "90%の幅（上）": round(gain["90%の幅（上）"], 5)})
    return rows


def regular_rows(races: pd.DataFrame, cells: pd.DataFrame) -> list[dict[str, object]]:
    """通常予想のいちばん確率の高い馬の的中率と単勝の回収率（確定の払戻）。下位の区分は、探す期間の差で決めたもの。"""
    frame = regular_horses()
    frame["確率"] = form_probabilities(frame)[0][STAGE_FORM]
    frame = frame[frame["date"] >= _REGULAR_FIRST]
    top = frame.loc[frame.groupby("race_id", sort=False)["確率"].idxmax()].merge(races.drop(columns=["date"]), on="race_id", how="inner")
    count = np.zeros(len(top), dtype=int)
    for _, row in cells.sort_values(f"{_SEARCH}の差", ascending=False).tail(_THIRD).iterrows():
        count += (top[row["切り口"]] == row["区分"]).to_numpy().astype(int)
    rows = []
    for name, mask in (("全部のレース", np.ones(len(top), dtype=bool)), ("下位の区分に2つ以上入るレースを除く", count < 2), ("下位の区分に2つ以上入るレースだけ", count >= 2)):
        part = top[mask]
        back = day_ratio_interval(np.where(part["won"], part["final_odds"], 0.0), np.ones(len(part)), part["date"].to_numpy())
        rows.append({"レースの集まり": name, "レース": len(part), "的中率": round(float(part["won"].mean()), 4), "単勝の回収率": round(back["比"], 3),
                     "90%の幅（下）": round(back["90%の幅（下）"], 3), "90%の幅（上）": round(back["90%の幅（上）"], 3)})
    return rows


if __name__ == "__main__":
    main()
