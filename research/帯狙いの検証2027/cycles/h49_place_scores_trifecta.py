"""入口 H49: 段を当てる専用のモデル（H45 の作り方 B）を足した段の点数を、確定の3連単の市場に足すと、今の段の点数（H37）より当たる組を見分けられるかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h49_place_scores_trifecta.py

- 先に ``h45_place_models.py`` と ``h37_stage_scores_trifecta.py`` を動かしておく。
- 馬の点数は s1（今のまま）・s2・s3（その段の専用のモデル5つを足して重ねたもの）。重ね方・3連単の形・重みの決め方は H37 と同じ。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H49-段の専用モデルを3連単に.md``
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
from 帯狙いの検証2027.cycles.conditional_logit import ConditionalLogit  # noqa: E402
from 帯狙いの検証2027.cycles.h23_narrowing_races import YEARS, race_rows  # noqa: E402
from 帯狙いの検証2027.cycles.h29_finish_stages import T_COLUMNS  # noqa: E402
from 帯狙いの検証2027.cycles.h37_stage_scores_trifecta import STAGE_COLUMNS, build_stage_scores, features_of, form_row, in_period  # noqa: E402
from 帯狙いの検証2027.cycles.h45_place_models import place_columns, place_scores  # noqa: E402
from 帯狙いの検証2027.cycles.race_day_table import complete_races  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_horses import G_COLUMNS, variant_horses  # noqa: E402

CURRENT, NEW = "今の段の点数（H37）", "段の専用モデルを足した段の点数"
#: 形の名前 → 組の材料（列の名前, 着順の位置）。
FORMS = {CURRENT: [("s1", 0), ("s2", 1), ("s3", 2)], NEW: [("s1", 0), ("p2", 1), ("p3", 2)], "3着だけ専用モデルを足す": [("s1", 0), ("s2", 1), ("p3", 2)]}
_MORE = {"s2": place_columns("b2"), "s3": place_columns("b3")}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    scores = both_scores()
    cache = ComboYearCache(COMBOS, CACHE)
    tables: dict[str, list[pd.DataFrame]] = {name: [] for name in FORMS}
    previous = None
    for year in YEARS:
        current = attach_scores(cache.load(year), scores, ["s1", "s2", "s3", "p2", "p3"])
        if previous is not None:
            for name, parts in FORMS.items():
                weights = ConditionalLogit().fit(features_of(previous, parts), previous[0].payout > 0, previous[0].starts[:-1], np.array([1.0, 1.0, 0.5, 0.5]))
                probability = ConditionalLogit.probability(features_of(current, parts), weights, current[0].starts[:-1])
                tables[name].append(race_rows(current[0], probability))
                print(year, name, [round(float(value), 2) for value in weights], flush=True)
        previous = current
    joined = {name: pd.concat(parts, ignore_index=True) for name, parts in tables.items()}
    text = ["# H49 段を当てる専用のモデルを足した段の点数を、確定の3連単の市場に足す", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            "「今の形との差」は、今の段の点数（H37 の登録した形）との差。主な指標は、確かめる期間の「段の専用モデルを足した段の点数」の行。", ""]
    for period in ("確かめる", "探す"):
        text += [f"## 期間: {period}", "", pd.DataFrame([form_row(name, in_period(table, period), in_period(joined[CURRENT], period)) for name, table in joined.items()]).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H49-段の専用モデルを3連単に.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def both_scores() -> pd.DataFrame:
    """馬ごとの、今の段の点数（s1・s2・s3）と、段の専用のモデルを足した段の点数（p2・p3）。同じレース（全部の列のそろったレース）で作り直す。"""
    frame = variant_horses().merge(place_scores().drop(columns=["date"]), on=["race_id", "no"], how="left")
    frame = complete_races(frame, ["q_final", *G_COLUMNS, *T_COLUMNS, *_MORE["s2"], *_MORE["s3"]])
    frame["year"] = frame["date"].dt.year
    plain = build_stage_scores(frame.copy())
    more = build_stage_scores(frame.copy(), _MORE).rename(columns={"s2": "p2", "s3": "p3"})
    return plain.merge(more[["race_id", "no", "p2", "p3"]], on=["race_id", "no"], how="inner")


if __name__ == "__main__":
    main()
