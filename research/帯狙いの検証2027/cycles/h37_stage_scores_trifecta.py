"""入口 H37: 段ごとの点数（1着・2着・3着の段で重ねた馬の点数）を、確定の3連単の市場に足すと、今の形より当たる組を見分けられるかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h37_stage_scores_trifecta.py

- 先に ``h27_family_variants.py``（1着用 g_ と3着以内用 t_ の系統のモデル）と ``h24_stacked_common.py``（今の形の点数）を動かしておく。
- 馬の点数 s1・s2・s3 は、段ごとに [確定の単勝・g_ 5つ・t_ 5つ] を重ねた重み（当てる年より前の年だけで決める）を、その年の全部の馬に当てたもの。
- 3連単の重みは、前の年の確定の板で決める。表は、探す期間（2022〜2024年）と確かめる期間（2025年1月〜2026年9月）に分けて出す。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H37-段ごとの点数を3連単に.md`` と、馬ごとの点数（``cache/H37-段ごとの点数.parquet``）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.combo_year_cache import ComboYearCache  # noqa: E402
from 帯狙いの検証2027.analysis.paths import CACHE, COMBOS, OUT  # noqa: E402
from 帯狙いの検証2027.cycles.combo_scores import attach_scores  # noqa: E402
from 帯狙いの検証2027.cycles.common_table import EXTRA_FIRST  # noqa: E402
from 帯狙いの検証2027.cycles.conditional_logit import ConditionalLogit  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval, day_ratio_interval  # noqa: E402
from 帯狙いの検証2027.cycles.forward_weights import forward_fit, race_starts  # noqa: E402
from 帯狙いの検証2027.cycles.h23_narrowing_races import YEARS, race_rows, tier_summary  # noqa: E402
from 帯狙いの検証2027.cycles.h24_stacked_common import SCORES  # noqa: E402
from 帯狙いの検証2027.cycles.h29_finish_stages import T_COLUMNS  # noqa: E402
from 帯狙いの検証2027.cycles.race_day_table import complete_races  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_horses import G_COLUMNS, PERIODS, variant_horses  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_score import FORWARD_YEARS  # noqa: E402
from 帯狙いの検証2027.cycles.stage_rows import STAGES, stage_frame  # noqa: E402

FILE = "H37-段ごとの点数.parquet"
STAGE_COLUMNS = ["s1", "s2", "s3"]
_CURRENT = "e_stack"
#: 形の名前 → 組の材料（列の名前, 着順の位置）の並び。先頭に3連単の市場の対数が付く。
FORMS = {
    "今の形（1着用の点数を3頭に）": [(_CURRENT, 0), (_CURRENT, 1), (_CURRENT, 2)],
    "段ごとの点数（登録した形）": [("s1", 0), ("s2", 1), ("s3", 2)],
    "1着だけ段の点数・2着3着は今の形": [("s1", 0), (_CURRENT, 1), (_CURRENT, 2)],
}
_MAIN = "段ごとの点数（登録した形）"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    scores = stage_scores()
    cache = ComboYearCache(COMBOS, CACHE)
    tables: dict[str, list[pd.DataFrame]] = {name: [] for name in FORMS}
    previous = None
    for year in YEARS:
        current = attach_scores(cache.load(year), scores, [_CURRENT, *STAGE_COLUMNS])
        if previous is not None:
            for name, parts in FORMS.items():
                weights = ConditionalLogit().fit(features_of(previous, parts), previous[0].payout > 0, previous[0].starts[:-1], np.array([1.0, 1.0, 0.5, 0.5]))
                probability = ConditionalLogit.probability(features_of(current, parts), weights, current[0].starts[:-1])
                tables[name].append(race_rows(current[0], probability))
                print(year, name, [round(float(value), 2) for value in weights], flush=True)
        previous = current
    joined = {name: pd.concat(parts, ignore_index=True) for name, parts in tables.items()}
    text = ["# H37 段ごとの点数を、確定の3連単の市場に足す", "", "JV-Data 由来の値を含むため Git の対象外。", ""]
    for period in ("探す", "確かめる"):
        text += [f"# 期間: {period}", "", "## 形ごとの上積み・割安の組（合わせた確率 ÷ 市場 1.2 以上・100〜1,000倍）・帯の買い目（全レースを 1万円まで）", "",
                 pd.DataFrame([form_row(name, in_period(table, period), in_period(joined["今の形（1着用の点数を3頭に）"], period)) for name, table in joined.items()]).to_markdown(index=False), "",
                 f"## {_MAIN}: 見込みの回収率の高い順に絞った段ごと", "", pd.DataFrame(tier_summary(in_period(joined[_MAIN], period))).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H37-段ごとの点数を3連単に.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def stage_scores() -> pd.DataFrame:
    """馬ごとの、今の形の点数（e_stack）と段ごとの点数（s1・s2・s3）。とっておいた表があれば読む。"""
    path = CACHE / FILE
    if not path.exists():
        build_stage_scores(stage_inputs()).to_parquet(path, index=False)
    return pd.read_parquet(path).merge(pd.read_parquet(CACHE / SCORES, columns=["race_id", "no", _CURRENT]), on=["race_id", "no"], how="inner")


def stage_inputs() -> pd.DataFrame:
    """段ごとの点数の元になる馬の表（1着用 g_ と3着以内用 t_ のそろったレースだけ。レース・馬番の順）。"""
    frame = complete_races(variant_horses(), ["q_final", *G_COLUMNS, *T_COLUMNS])
    frame["year"] = frame["date"].dt.year
    return frame


def build_stage_scores(frame: pd.DataFrame, more: dict[str, list[str]] | None = None, only: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """段ごとに重みを決めて（前の年まで。10月から先は固定）、その年の全部の馬に当てる。``frame`` は ``stage_inputs`` の形。

    ``more`` は、段の点数の名前（s1・s2・s3）→ その段でだけ足して重ねる列（省くと、1着用 ＋ 3着以内用の 10個だけ）。
    ``only`` は、段の点数の名前 → その段で重ねる列の全部（渡した段は、1着用 ＋ 3着以内用の 10個の代わりに、これだけを重ねる）。
    """
    late, years = frame["date"].to_numpy() >= EXTRA_FIRST, frame["year"].to_numpy()
    for name, (_, place) in zip(STAGE_COLUMNS, STAGES.items()):
        columns = (only or {}).get(name) or [*G_COLUMNS, *T_COLUMNS, *(more or {}).get(name, [])]
        values = frame[columns].to_numpy()
        part = stage_frame(frame[~late].reset_index(drop=True), place)
        stacked = np.column_stack([np.log(part["q_final"].to_numpy()), part[columns].to_numpy()])
        forward = forward_fit(stacked, part["won"].to_numpy(), part["race_id"].to_numpy(), part["year"].to_numpy(), FORWARD_YEARS)
        fixed = fixed_weights(part, columns)
        frame[name] = np.nan
        for year, weights in forward.weights.items():
            rows = ~late & (years == year)
            frame.loc[rows, name] = values[rows] @ weights[1:]
        frame.loc[late, name] = values[late] @ fixed[1:]
        print({"段": name, "固定の重み": [round(float(value), 2) for value in fixed]}, flush=True)
    return frame.loc[frame[STAGE_COLUMNS[0]].notna(), ["race_id", "date", "no", *STAGE_COLUMNS]]


def fixed_weights(part: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """1つの段の、10月から先に当てる固定の重み（先頭は市場の指数）。重みを年ごとに決め始めた年から先の行で決める。``part`` は ``stage_frame`` の形。"""
    fit = part["year"].to_numpy() >= FORWARD_YEARS[0]
    stacked = np.column_stack([np.log(part["q_final"].to_numpy()), part[columns].to_numpy()])[fit]
    return ConditionalLogit().fit(stacked, part["won"].to_numpy()[fit], race_starts(part["race_id"].to_numpy()[fit]), np.append(1.0, np.zeros(len(columns))))


def fixed_stage_weights(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """段の点数の名前（s1・s2・s3）→ 固定の重み。``frame`` は ``stage_inputs`` の形（2026年9月までの行だけを使う）。"""
    columns = [*G_COLUMNS, *T_COLUMNS]
    early = frame[frame["date"].to_numpy() < EXTRA_FIRST].reset_index(drop=True)
    return {name: fixed_weights(stage_frame(early, place), columns) for name, place in zip(STAGE_COLUMNS, STAGES.values())}


def features_of(year: tuple, parts: list[tuple[str, int]]) -> np.ndarray:
    combos, logs = year
    return np.column_stack([np.log(combos.q.astype(np.float64)), *[logs[name][:, position] for name, position in parts]])


def in_period(table: pd.DataFrame, name: str) -> pd.DataFrame:
    first, last = (pd.Timestamp(value) for value in PERIODS[name])
    return table[(table["date"] >= first) & (table["date"] <= last)].reset_index(drop=True)


def form_row(name: str, table: pd.DataFrame, current: pd.DataFrame) -> dict[str, object]:
    days = table["date"].to_numpy()
    gain = day_mean_interval(table["上積み"].to_numpy(), days)
    both = table.merge(current[["rid", "上積み"]], on="rid", suffixes=("", "_今"))
    gap = day_mean_interval((both["上積み"] - both["上積み_今"]).to_numpy(), both["date"].to_numpy())
    value = day_ratio_interval(table["割安の払戻"].to_numpy(), table["割安の組"].to_numpy() * 100.0, days)
    bought = day_ratio_interval(table["払戻"].to_numpy(), table["投資"].to_numpy(), days)
    return {"形": name, "レース": len(table), "上積み": round(gain["平均"], 5), "今の形との差": f"{gap['平均']:+.5f}（{gap['90%の幅（下）']:+.5f}〜{gap['90%の幅（上）']:+.5f}・p {gap['片側のp']:.4f}）",
            "割安の組": int(table["割安の組"].sum()), "割安の見込み": round(float(table["割安の見込み"].sum()), 1), "割安の的中": int(table["割安の的中"].sum()),
            "割安の回収率": f"{value['比']:.3f}（{value['90%の幅（下）']:.3f}〜{value['90%の幅（上）']:.3f}）",
            "帯の買い目の見込みの回収率": round(float(table["見込みの払戻"].sum() / table["投資"].sum()), 3),
            "帯の買い目の回収率": f"{bought['比']:.3f}（{bought['90%の幅（下）']:.3f}〜{bought['90%の幅（上）']:.3f}）",
            "見込みの的中": round(float(table["見込みの的中"].sum()), 1), "的中": int(table["的中"].sum()), "帯": int(table["帯"].sum())}


if __name__ == "__main__":
    main()
