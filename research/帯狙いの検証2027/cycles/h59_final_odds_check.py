"""入口 H59: 固定した重みの確定オッズの見立てを、封をした期間（2027年1月3日〜6月30日）のレースで、期間が終わってから1回だけ数える。

    uv run python research/帯狙いの検証2027/cycles/h59_final_odds_check.py <元DB の写し>               # 2027年7月1日から。1回だけ
    uv run python research/帯狙いの検証2027/cycles/h59_final_odds_check.py <元DB の写し> --rehearsal   # もう結果を見た期間（2026年10月1日〜12月13日）での練習

先に、その期間の時系列オッズを取り直しておく（毎日の取り込みだけでは、120・60・30分前の断面がそろわない）。数え方は、値を固定した日（2027-01-02）のうちに書いた。
- 表: 発走 120・60・30・10分前の単勝の断面・10分前の馬連と複勝の比・確定の単勝が、全部の馬でそろった平地のレース。断面のそろったレースの割合も出す。
- 主な指標（判定はこれだけ）: レースごとの KL（確定 ‖ 見立て）が、単勝の動きだけの見立て（H48 の形）より小さくなった分の平均が 0 より大きいか。線は 0.05 ÷ 4。
- 並べる: 10分前そのままとの差・人気の帯ごと・期待値 1.0 以上の馬が確定でも残る割合・見立てで外した馬と残した馬の単勝の回収率。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H59-確定オッズの見立ての最終の確かめ.md``（練習は ``H59-数え方の練習.md``）
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))

from 共通 import keys  # noqa: E402
from 共通.db import open_db  # noqa: E402
from 帯狙い.virtual_store import VirtualStore  # noqa: E402
from 帯狙い.virtual_win_picks import ALL_HORSES, PLAIN, PLUS  # noqa: E402
from 帯狙い.win_snapshot_repository import WinSnapshotRepository  # noqa: E402
from yosou.shared.betting import TicketType  # noqa: E402
from yosou.shared.feature.odds import TOP2_RATE, TOP3_RATE, MarketPlaces  # noqa: E402
from yosou.shared.repository import POOLS, FinalOddsRepository, PayoutRepository, RaceDayRange  # noqa: E402

from 帯狙いの検証2027.analysis.paths import CACHE, FORECASTS, OUT  # noqa: E402
from 帯狙いの検証2027.cycles.forward_fingerprint import FINGERPRINT, changed_files  # noqa: E402
from 帯狙いの検証2027.cycles.forward_freeze import FOLDER  # noqa: E402
from 帯狙いの検証2027.cycles.forward_weights import race_starts  # noqa: E402
from 帯狙いの検証2027.cycles.h37_stage_scores_trifecta import FILE as STAGE_FILE  # noqa: E402
from 帯狙いの検証2027.cycles.h48_final_odds_forecast import band_rows, gain_row, value_rows  # noqa: E402
from 帯狙いの検証2027.cycles.h52_forecast_value_filter import gap_row, group_row, with_values  # noqa: E402
from 帯狙いの検証2027.cycles.h56_pre_race_quinella_place_gap import PLACE, QUINELLA  # noqa: E402
from 帯狙いの検証2027.cycles.h57_final_odds_with_pool_gap import BASE, MAIN, materials_of  # noqa: E402
from 帯狙いの検証2027.cycles.h59_final_odds_freeze import FILE as WEIGHTS_FILE  # noqa: E402
from 帯狙いの検証2027.cycles.market_forecast_logit import MarketForecastLogit  # noqa: E402
from 帯狙いの検証2027.cycles.pool_snapshots import PoolSnapshots  # noqa: E402
from 帯狙いの検証2027.cycles.research_period import FIX_DAY, RESEARCH_LAST_DAY, SEALED_FIRST_DAY, SEALED_LAST_DAY, check_research_dates  # noqa: E402
from 帯狙いの検証2027.cycles.sealed_evaluation import REHEARSAL_FIRST, check_period_over, forecast_picks, recorded_picks  # noqa: E402
from 帯狙いの検証2027.cycles.sealed_measures import LINE  # noqa: E402

RESULT, REHEARSAL = OUT / "研究" / "H59-確定オッズの見立ての最終の確かめ.md", OUT / "研究" / "H59-数え方の練習.md"
#: 動きを見る単勝の断面（発走の何分前か）と、決める時点（単勝・馬連・複勝の板を見る）。
_EARLIER, _DECISION = (120, 60, 30), 10
#: 比の列 →（券種の列の名前, 比べる単勝側の率）。下限は本番の材料と同じ（0 は対数にできない）。
_GAPS = {QUINELLA: ("pool_quinella_top2", TOP2_RATE), PLACE: ("pool_place_top3", TOP3_RATE)}
_FLOOR = 1e-6
#: 断面のそろったレースが、平地のレースのこの割合より少なければ、取り直しが足りないと見て数えない。
_ENOUGH = 0.8
_JUMP_TRACKS = (51, 59)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    copy, rehearsal = sys.argv[1], "--rehearsal" in sys.argv[2:]
    if not rehearsal and RESULT.exists():
        print(f"H59 の最終の確かめはもう済んでいる（数え直さない）: {RESULT}")
        return
    if not rehearsal:
        check_period_over(date.today())
    broken = changed_files(FOLDER, json.loads(FINGERPRINT.read_text(encoding="utf-8"))["ファイル"])
    if broken:
        raise SystemExit(f"固定した値が指紋と違う（数えない）: {broken}")
    first, last = (REHEARSAL_FIRST, RESEARCH_LAST_DAY) if rehearsal else (SEALED_FIRST_DAY, SEALED_LAST_DAY)
    with open_db(copy, use_lock=False) as con:
        horses, flat = snapshot_table(con, first, last)
        wins = PayoutRepository(con, TicketType.WIN).read(RaceDayRange(first, last))
    complete = horses["race"].nunique()
    if rehearsal:
        check_research_dates(horses["date"], "練習に使う断面の表")
    elif complete < _ENOUGH * flat:
        raise SystemExit(f"断面のそろったレースが {complete}/{flat} しかない。時系列オッズを取り直してから数える")
    picks = forecast_picks(FORECASTS, first, last, pd.read_parquet(CACHE / STAGE_FILE)) if rehearsal else recorded_picks(VirtualStore().records(), first, last)
    head = ["# H59 の数え方の練習（もう結果を見た期間。確かめには数えない）" if rehearsal else "# H59 確定オッズの見立ての最終の確かめ（1回だけ）", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"数えた日: {date.today()}。期間: {first}〜{last}。固定した値は指紋と同じ（固定した日 {FIX_DAY}）。平地のレース {flat} のうち、断面のそろったレース {complete}。", ""]
    text = [*head, *check_text(horses, json.loads(WEIGHTS_FILE.read_text(encoding="utf-8")), picks, wins)]
    target = REHEARSAL if rehearsal else RESULT
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text))


def snapshot_table(con: duckdb.DuckDBPyConnection, first: date, last: date) -> tuple[pd.DataFrame, int]:
    """断面と比と確定の単勝が全部の馬でそろった平地のレースの馬の表と、確定の単勝のある平地のレースの数。

    列: race（レースの番号）・race_id・date・no・q120・q60・q30・q10・q_final（単勝のオッズの逆数をレースで合計 1 に）・win10・final_odds・比の2列。
    """
    final = FinalOddsRepository(con, TicketType.WIN).read(RaceDayRange(first, last))
    final = final[~final["race_id"].isin(_jump_races(con, first, last))]
    table = pd.DataFrame({"race_id": final["race_id"].astype(str), "no": final["combo"].astype(int), "final_odds": final["odds"].astype(float)})
    flat, span = table["race_id"].nunique(), (first.isoformat(), last.isoformat())
    for minutes in (*_EARLIER, _DECISION):
        table = table.merge(snapshot_share(WinSnapshotRepository().read(con, *span, minutes), minutes), on=["race_id", "no"], how="left")
    specs = {spec.column: spec for spec in POOLS}
    for name, (column, _) in _GAPS.items():
        table = table.merge(PoolSnapshots(con).read(specs[column], *span, _DECISION).rename(columns={"share": name}), on=["race_id", "no"], how="left")
    return with_shares(table), flat


def snapshot_share(shown: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """1つの断面の、馬ごとの単勝オッズ（``win<分>``）と、オッズの逆数をその断面の全部の馬で合計 1 にそろえた値（``q<分>``。重みを決めた H07 の表と同じ作り）。"""
    priced = shown[shown["odds"] > 0]
    inverse = 1.0 / priced["odds"].astype(float)
    return pd.DataFrame({"race_id": priced["race_id"].astype(str), "no": priced["combo"].astype(int), f"win{minutes}": priced["odds"].astype(float),
                         f"q{minutes}": inverse / inverse.groupby(priced["race_id"]).transform("sum")})


def with_shares(table: pd.DataFrame) -> pd.DataFrame:
    """断面・券種の確率・確定の単勝（``snapshot_table`` の途中の表）がそろったレースだけにして、10分前と確定の市場の確率と、比の対数を付ける。"""
    needed = ["final_odds", f"win{_DECISION}", *[f"q{minutes}" for minutes in _EARLIER], *_GAPS]
    known = table[needed].notna().all(axis=1).groupby(table["race_id"]).transform("all")
    kept = table[known].sort_values(["race_id", "no"], kind="stable").reset_index(drop=True)
    kept["race"] = pd.factorize(kept["race_id"])[0]
    kept["date"] = pd.to_datetime(kept["race_id"].str[:8], format="%Y%m%d")
    for name, column in (("q_final", "final_odds"), (f"q{_DECISION}", f"win{_DECISION}")):
        inverse = 1.0 / kept[column]
        kept[name] = inverse / inverse.groupby(kept["race"]).transform("sum")
    market = MarketPlaces().of(kept.rename(columns={f"win{_DECISION}": "win_odds"}))
    for name, (_, rate) in _GAPS.items():
        kept[name] = np.log(kept[name].clip(lower=_FLOOR)) - np.log(market[rate].astype(float).clip(lower=_FLOOR))
    return kept


def check_text(horses: pd.DataFrame, fixed: dict[str, Any], picks: list[dict[str, Any]], wins: pd.DataFrame) -> list[str]:
    """主な指標の1行と、並べる表。``fixed`` は固定した重み（``h59_final_odds_freeze.py`` の書いた形）。"""
    materials, starts = materials_of(horses), race_starts(horses["race"].to_numpy())
    forecasts = {name: MarketForecastLogit.probability(np.column_stack([materials[item] for item in form["材料"]]), np.array(form["重み"]), starts) for name, form in fixed["形"].items()}
    horses = horses.assign(rank10=horses.groupby("race")["q10"].rank(ascending=False, method="first"))
    main_row = gain_row(horses, forecasts[MAIN], forecasts[BASE], MAIN, BASE)
    shown = [gain_row(horses, forecasts[name], horses["q10"].to_numpy(), name, "10分前そのまま") for name in (MAIN, BASE)]
    text = ["## 主な指標（判定はこの1行だけ）", "", pd.DataFrame([{"案": "H59", **main_row, "線": LINE, "線を超えたか": "超えた" if main_row["片側のp"] < LINE else "超えない"}]).to_markdown(index=False), "",
            "# 並べる表（判定に使わない）", "", "## 10分前の単勝そのままとの差", "", pd.DataFrame(shown).to_markdown(index=False), "",
            *[line for name in (MAIN, BASE) for line in (f"## 人気の帯ごとの食い違い: {name}", "", pd.DataFrame(band_rows(horses, forecasts[name])).to_markdown(index=False), "")]]
    return text + _value_text(horses.assign(forecast=forecasts[MAIN]), picks, wins)


def _value_text(horses: pd.DataFrame, picks: list[dict[str, Any]], wins: pd.DataFrame) -> list[str]:
    """期待値 1.0 以上の馬の残り方（予想そのまま）と、見立てで外した馬・残した馬の単勝（予想＋点数。H58 の形）。単勝の見立てのあるレースだけ。"""
    chances = [{"race_id": item["rid"], "no": horse["馬番"], "model_win": horse["確率"], "確率": plus["確率"]}
               for item in picks for horse, plus in zip(item["見立て"][PLAIN][ALL_HORSES], item["見立て"][PLUS][ALL_HORSES])]
    if not chances:
        return ["単勝の見立てのあるレースが無いので、期待値の表は出さない。", ""]
    frame = horses.merge(pd.DataFrame(chances), on=["race_id", "no"], how="inner")
    winners = set(zip(wins["race_id"].astype(str), wins["combo"].astype(int)))
    frame["won"] = [pair in winners for pair in zip(frame["race_id"], frame["no"])]
    picked = with_values(frame.assign(ratio=frame["q10"] / frame["forecast"]))
    kept = picked["見立ての期待値"].to_numpy() >= 1.0
    return ["## 期待値 1.0 以上の馬が、確定でも 1.0 以上に残る割合（予想そのまま）", "", pd.DataFrame(value_rows(frame, frame["forecast"].to_numpy())).to_markdown(index=False), "",
            "## 見立てで外した馬と残した馬の単勝（予想＋点数。参考）", "", pd.DataFrame([gap_row(picked, kept)]).to_markdown(index=False), "",
            pd.DataFrame([group_row("残した馬", picked[kept]), group_row("外した馬", picked[~kept])]).to_markdown(index=False), ""]


def _jump_races(con: duckdb.DuckDBPyConnection, first: date, last: date) -> set[str]:
    """障害のレースの race_id（トラックコード 51〜59）。"""
    days = RaceDayRange(first, last)
    rows = con.execute(f"SELECT DISTINCT {keys.rid_expr()} FROM ra WHERE {days.condition()} AND TRY_CAST({keys.q('トラックコード')} AS INTEGER) BETWEEN {_JUMP_TRACKS[0]} AND {_JUMP_TRACKS[1]}", days.params).fetchall()
    return {str(row[0]) for row in rows}


if __name__ == "__main__":
    main()
