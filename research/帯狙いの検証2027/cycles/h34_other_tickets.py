"""入口 H34: 馬連・ワイド・3連複（控除が3連単より小さい）で、同じ点数で選んだ 100〜1,000倍の組の回収率が 100% を超えるかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h34_other_tickets.py

- 馬の点数は、段ごとの点数 s1・s2・s3（H37。1着用と3着以内用の系統のモデルを段ごとに重ねたもの）。組の材料は、組の馬の s1 の合計・s2 の合計・s3 の合計。
- 組の確率 ∝ 券種の確定の市場^w × exp(重み × 材料)。重みは前の年の確定の板で決める。
- 表は、探す期間（2022〜2024年）と確かめる期間（2025年1月〜2026年9月）に分けて出す。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H34-券種を変える.md``
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import CACHE, COMBOS, OUT  # noqa: E402
from 帯狙いの検証2027.cycles.combo_scores import attach_scores  # noqa: E402
from 帯狙いの検証2027.cycles.conditional_logit import ConditionalLogit  # noqa: E402
from 帯狙いの検証2027.cycles.h23_narrowing_races import YEARS, race_rows, tier_summary  # noqa: E402
from 帯狙いの検証2027.cycles.h37_stage_scores_trifecta import STAGE_COLUMNS, form_row, in_period, stage_scores  # noqa: E402
from 帯狙いの検証2027.cycles.ticket_boards import KINDS, TAKEOUT, load_board  # noqa: E402

_CURRENT = "e_stack"
#: 形の名前 → 組の材料にする点数の列（組の馬の合計を取る）。
FORMS = {"1着用の点数の合計（今の点数）": [_CURRENT], "段ごとの点数の合計（登録した形）": STAGE_COLUMNS}
_MAIN = "段ごとの点数の合計（登録した形）"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    scores = stage_scores()
    text = ["# H34 券種を変える（馬連・ワイド・3連複）", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            "対象は、合わせた確率 ÷ 市場 が 1.2 以上・100〜1,000倍の組（1万円で帯に届くのは 100倍以上の組だけ）。", ""]
    for kind in KINDS:
        tables = kind_tables(kind, scores)
        for period in ("探す", "確かめる"):
            current = in_period(tables["1着用の点数の合計（今の点数）"], period)
            text += [f"# {kind}（控除 {TAKEOUT[kind]:.1%}）・期間: {period}", "",
                     pd.DataFrame([form_row(name, in_period(table, period), current) for name, table in tables.items()]).to_markdown(index=False), "",
                     f"## {_MAIN}: 帯の買い目の見込みの回収率の高い順に絞った段ごと", "", pd.DataFrame(tier_summary(in_period(tables[_MAIN], period))).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H34-券種を変える.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def kind_tables(kind: str, scores: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """形ごとの、レースごとの表（``race_rows`` の列）。重みは前の年の板で決める。"""
    tables: dict[str, list[pd.DataFrame]] = {name: [] for name in FORMS}
    previous = None
    for year in YEARS:
        current = attach_scores(load_board(COMBOS, CACHE, kind, year), scores, [_CURRENT, *STAGE_COLUMNS])
        if previous is not None:
            for name, columns in FORMS.items():
                weights = ConditionalLogit().fit(sum_features(previous, columns), previous[0].payout > 0, previous[0].starts[:-1], np.append(1.0, np.full(len(columns), 0.5)))
                probability = ConditionalLogit.probability(sum_features(current, columns), weights, current[0].starts[:-1])
                tables[name].append(race_rows(current[0], probability))
                print(kind, year, name, [round(float(value), 2) for value in weights], flush=True)
        previous = current
    return {name: pd.concat(parts, ignore_index=True) for name, parts in tables.items()}


def sum_features(year: tuple, columns: list[str]) -> np.ndarray:
    """組の材料: 券種の市場の対数と、列ごとの「組の馬の点数の合計」。"""
    combos, logs = year
    return np.column_stack([np.log(combos.q.astype(np.float64)), *[logs[name].sum(axis=1) for name in columns]])


if __name__ == "__main__":
    main()
