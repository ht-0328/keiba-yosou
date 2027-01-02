"""入口 H62（診断）: 確定の3連単の市場の読み違いが、ほかの券種の市場（3連複・馬連・単勝）との食い違いから見えるかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h62_trifecta_pool_gaps.py

- 組の材料は、同じ出来事に付いた2つの値段の差（``combo_pool_gaps.py``）。予想は使わない。
- 確率 ∝ 3連単の市場^w × exp(b · 材料)。重みは前の年の確定の板で決める。
- 確定の値どうしの比べなので、買い方ではない。今の段ごとの点数（s1・s2・s3）の上に足した形も並べる。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H62-3連単とほかの券種の食い違い.md``
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.combo_year import ComboYear  # noqa: E402
from 帯狙いの検証2027.analysis.combo_year_cache import ComboYearCache  # noqa: E402
from 帯狙いの検証2027.analysis.paths import CACHE, COMBOS, OUT  # noqa: E402
from 帯狙いの検証2027.cycles.combo_parts import take_races  # noqa: E402
from 帯狙いの検証2027.cycles.combo_pool_gaps import SIDE, dense_board, pool_gaps  # noqa: E402
from 帯狙いの検証2027.cycles.combo_scores import attach_scores  # noqa: E402
from 帯狙いの検証2027.cycles.common_table import refresh_market  # noqa: E402
from 帯狙いの検証2027.cycles.conditional_logit import ConditionalLogit  # noqa: E402
from 帯狙いの検証2027.cycles.h23_narrowing_races import YEARS, race_rows  # noqa: E402
from 帯狙いの検証2027.cycles.h24_stacked_common import MULTIPLIERS  # noqa: E402
from 帯狙いの検証2027.cycles.h37_stage_scores_trifecta import STAGE_COLUMNS, form_row, in_period, stage_scores  # noqa: E402
from 帯狙いの検証2027.cycles.ticket_boards import load_board  # noqa: E402

POOLS = ("3連複", "馬連", "単勝")
#: 形の名前 → 材料の名前（先頭に3連単の市場の対数が付く）。
FORMS = {"3連単の市場の指数だけ": [], "＋ 3連複との差だけ": ["3連複"], "＋ 3つの差": list(POOLS), "段ごとの点数": STAGE_COLUMNS, "段ごとの点数 ＋ 3つの差": [*STAGE_COLUMNS, *POOLS]}
#: 差を見る相手。
AGAINST = {"＋ 3連複との差だけ": "3連単の市場の指数だけ", "＋ 3つの差": "3連単の市場の指数だけ", "段ごとの点数 ＋ 3つの差": "段ごとの点数"}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    scores = stage_scores()
    wins = refresh_market(pd.read_parquet(CACHE / MULTIPLIERS, columns=["race_id", "date", "no"]))[["race_id", "no", "q_final"]]
    tables: dict[str, list[pd.DataFrame]] = {name: [] for name in FORMS}
    notes, previous = [], None
    for year in YEARS:
        current = year_materials(year, scores, wins)
        if previous is not None:
            for name, columns in FORMS.items():
                first = np.append(1.0, [0.5 if column in STAGE_COLUMNS else 0.0 for column in columns])
                weights = ConditionalLogit().fit(stacked(previous, columns), previous[0].payout > 0, previous[0].starts[:-1], first)
                probability = ConditionalLogit.probability(stacked(current, columns), weights, current[0].starts[:-1])
                tables[name].append(race_rows(current[0], probability))
                notes.append({"当てる年": year, "形": name, "重み（市場・材料の順）": str([round(float(value), 3) for value in weights])})
                print(notes[-1], flush=True)
        previous = current
    joined = {name: pd.concat(parts, ignore_index=True) for name, parts in tables.items()}
    text = ["# H62 3連単の市場と、ほかの券種の市場の食い違い", "", "JV-Data 由来の値を含むため Git の対象外。確定の値どうしの診断（買い方ではない。検定の数に入れない）。", ""]
    for period in ("確かめる", "探す"):
        text += [f"## 期間: {period}", "", "「今の形との差」は、相手の形との、当たった組の対数の確率の差。", "",
                 pd.DataFrame([{"相手": AGAINST[name], **form_row(name, in_period(joined[name], period), in_period(joined[AGAINST[name]], period))} for name in AGAINST]
                              + [{"相手": "（同じ形）", **form_row(name, in_period(joined[name], period), in_period(joined[name], period))} for name in FORMS if name not in AGAINST]).to_markdown(index=False), ""]
    text += ["## 決めた重み（前の年の板で）", "", pd.DataFrame(notes).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H62-3連単とほかの券種の食い違い.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text))


def year_materials(year: int, scores: pd.DataFrame, wins: pd.DataFrame) -> tuple[ComboYear, dict[str, np.ndarray]]:
    """1年ぶんの3連単の組と、組ごとの材料（段ごとの点数と、券種の差）。材料が全部の組でそろうレースだけ。"""
    combos, points = attach_scores(ComboYearCache(COMBOS, CACHE).load(year), scores, STAGE_COLUMNS)
    materials = {name: points[name][:, place] for place, name in enumerate(STAGE_COLUMNS)}
    boards = {name: _pool_board(name, year, combos.rids) for name in ("3連複", "馬連")}
    boards["単勝"] = _win_board(wins, combos.rids)
    materials |= pool_gaps(combos.race_of_row(), combos.h, combos.q.astype(np.float64), boards, combos.race_count)
    known = np.logical_and.reduceat(np.all([np.isfinite(values) for values in materials.values()], axis=0), combos.starts[:-1])
    races = np.flatnonzero(known)
    rows = known[combos.race_of_row()]
    return take_races(combos, races), {name: values[rows] for name, values in materials.items()}


def _pool_board(kind: str, year: int, rids: np.ndarray) -> np.ndarray:
    """``rids`` の並びのレースの、券種 ``kind`` の市場の確率（番地で引ける形。板の無いレースは 0）。"""
    board = load_board(COMBOS, CACHE, kind, year)
    place = pd.Series(np.arange(len(rids)), index=rids).reindex(board.rids).to_numpy()
    at = place[board.race_of_row()]
    used = np.isfinite(at)
    return dense_board(at[used].astype(np.int64), board.h[used], board.q[used].astype(np.float64), len(rids))


def _win_board(wins: pd.DataFrame, rids: np.ndarray) -> np.ndarray:
    place = pd.Series(np.arange(len(rids)), index=rids.astype(str)).reindex(wins["race_id"]).to_numpy()
    used = np.isfinite(place) & wins["q_final"].notna().to_numpy()
    table = np.zeros((len(rids), SIDE))
    table[place[used].astype(np.int64), wins["no"].to_numpy(dtype=np.int64)[used]] = wins["q_final"].to_numpy()[used]
    return table


def stacked(year: tuple[ComboYear, dict[str, np.ndarray]], columns: list[str]) -> np.ndarray:
    combos, materials = year
    return np.column_stack([np.log(combos.q.astype(np.float64)), *[materials[name] for name in columns]])


if __name__ == "__main__":
    main()
