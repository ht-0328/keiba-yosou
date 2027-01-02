"""入口 H38・H32: 年ごとの点数の大きさをそろえると見込みの高すぎが消えるか、その点数で勝負レースを見分けられるかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h38_stable_scores.py

- そろえ方: 系統のモデルの倍率の対数（1着用 g_・3着以内用 t_）を、その年の全部の馬の散らばりで割り、それより前の年の散らばりの中央値を掛ける（当たり外れを使わない）。
- 馬の単位（単勝の市場）と、3連単の段（H37 の形）の両方で、そろえない形と比べる。
- H32: レースを「帯の買い目の見込みの回収率」の高い順に並べ、上位 10% と残りの上積みの差、絞った段ごとの 的中 ÷ 見込み を出す。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H38-点数の大きさをそろえる.md``、馬ごとの点数（``cache/H38-段ごとの点数（そろえた）.parquet``）、
レースごとの表（``cache/H38-レースの表（<形>）.parquet``）。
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
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval  # noqa: E402
from 帯狙いの検証2027.cycles.h23_narrowing_races import YEARS, main_row, race_rows, tier_summary  # noqa: E402
from 帯狙いの検証2027.cycles.h29_finish_stages import T_COLUMNS  # noqa: E402
from 帯狙いの検証2027.cycles.h37_stage_scores_trifecta import FILE as PLAIN_FILE  # noqa: E402
from 帯狙いの検証2027.cycles.h37_stage_scores_trifecta import STAGE_COLUMNS, build_stage_scores, features_of, in_period, stage_inputs  # noqa: E402
from 帯狙いの検証2027.cycles.race_signals import race_table  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_horses import G_COLUMNS, PERIODS, with_scores  # noqa: E402
from 帯狙いの検証2027.cycles.tier_table import tier_masks  # noqa: E402

FILE = "H38-段ごとの点数（そろえた）.parquet"
#: 形の名前 → 馬ごとの点数の表。
FORMS = {"そろえない（H37）": PLAIN_FILE, "そろえた": FILE}
_PARTS = [("s1", 0), ("s2", 1), ("s3", 2)]
_SHOWN = ("探す", "確かめる")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    plain = stage_inputs()
    steady = rescaled(plain, [*G_COLUMNS, *T_COLUMNS])
    horse = {"そろえない": with_scores(plain, G_COLUMNS), "そろえた": with_scores(steady, G_COLUMNS)}
    if not (CACHE / FILE).exists():
        build_stage_scores(steady).to_parquet(CACHE / FILE, index=False)
    tables = {name: race_tables(name) for name in FORMS}
    text = ["# H38・H32 年ごとの点数の大きさをそろえる／勝負レースを見分ける", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            "## 1. 馬の単位（単勝の市場）: そろえた形の、そろえない形との差（勝ち馬の対数の確率。レースごと）", "", pd.DataFrame(_horse_rows(horse)).to_markdown(index=False), "",
            "## 2. 年ごとの、実際 ÷ 自分の見込み（馬の単位。全部のレースと、見込みの上位 10% のレース）", "", pd.DataFrame(_year_rows(horse)).to_markdown(index=False), ""]
    for period in _SHOWN:
        text += [f"# 3連単の段・期間: {period}", "", "## 上位 10% のレースと残りの、上積みの差（H32 の主な指標）", "",
                 pd.DataFrame([main_row(name, in_period(table, period)) for name, table in tables.items()]).to_markdown(index=False), ""]
        for name, table in tables.items():
            text += [f"## {name}: 帯の買い目の見込みの回収率の高い順に絞った段ごと", "", pd.DataFrame(tier_summary(in_period(table, period))).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H38-点数の大きさをそろえる.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def rescaled(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """``columns`` を、年ごとの散らばりで割り、それより前の年の散らばりの中央値を掛ける（最初の年はそのまま）。"""
    result = frame.copy()
    years = result["year"].to_numpy()
    for name in columns:
        spread = result.groupby("year")[name].std()
        for year in spread.index[1:]:
            result.loc[years == year, name] = result.loc[years == year, name] * float(spread[spread.index < year].median() / spread[year])
    return result


def race_tables(name: str) -> pd.DataFrame:
    """形 ``name`` の、レースごとの表（``h23_narrowing_races.race_rows`` の列）。3連単の重みは前の年の確定の板で決める。とっておく。"""
    path = CACHE / f"H38-レースの表（{name}）.parquet"
    if path.exists():
        return pd.read_parquet(path)
    scores = pd.read_parquet(CACHE / FORMS[name])
    cache = ComboYearCache(COMBOS, CACHE)
    parts, previous = [], None
    for year in YEARS:
        current = attach_scores(cache.load(year), scores, STAGE_COLUMNS)
        if previous is not None:
            weights = ConditionalLogit().fit(features_of(previous, _PARTS), previous[0].payout > 0, previous[0].starts[:-1], np.array([1.0, 1.0, 0.5, 0.5]))
            parts.append(race_rows(current[0], ConditionalLogit.probability(features_of(current, _PARTS), weights, current[0].starts[:-1])))
            print(year, name, [round(float(value), 2) for value in weights], flush=True)
        previous = current
    table = pd.concat(parts, ignore_index=True)
    table.to_parquet(path, index=False)
    return table


def _horse_rows(horse: dict[str, pd.DataFrame]) -> list[dict[str, object]]:
    tables = {name: race_table(frame, frame["p"].to_numpy()) for name, frame in horse.items()}
    rows = []
    for period in _SHOWN:
        first, last = (pd.Timestamp(value) for value in PERIODS[period])
        keep = ((tables["そろえない"]["date"] >= first) & (tables["そろえない"]["date"] <= last)).to_numpy()
        gap = day_mean_interval((tables["そろえた"]["実際"] - tables["そろえない"]["実際"]).to_numpy()[keep], tables["そろえない"]["date"].to_numpy()[keep])
        rows.append({"期間": period, "レース": gap["レース"], "そろえない形の上積み": round(float(tables["そろえない"]["実際"].to_numpy()[keep].mean()), 5),
                     "そろえた形の上積み": round(float(tables["そろえた"]["実際"].to_numpy()[keep].mean()), 5), "差": round(gap["平均"], 5),
                     "90%の幅（下）": round(gap["90%の幅（下）"], 5), "90%の幅（上）": round(gap["90%の幅（上）"], 5), "片側のp": round(gap["片側のp"], 4)})
    return rows


def _year_rows(horse: dict[str, pd.DataFrame]) -> list[dict[str, object]]:
    rows = []
    for name, frame in horse.items():
        table = race_table(frame, frame["p"].to_numpy())
        for year, part in table.groupby("year"):
            top = part[tier_masks(part["見込み"].to_numpy(), part["year"].to_numpy())[0.1]]
            rows.append({"形": name, "年": int(year), "レース": len(part), "実際の上積み": round(float(part["実際"].mean()), 5), "自分の見込み": round(float(part["見込み"].mean()), 5),
                         "実際 ÷ 見込み": round(float(part["実際"].mean() / part["見込み"].mean()), 2), "上位10%の実際": round(float(top["実際"].mean()), 5),
                         "上位10%の 実際 ÷ 見込み": round(float(top["実際"].mean() / top["見込み"].mean()), 2)})
    return rows


if __name__ == "__main__":
    main()
