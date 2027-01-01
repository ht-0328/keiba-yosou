"""研究が材料に使う学習用の表（本体の当日の表）が、そのレースの日から先の結果を使っていないことのテスト。合成DB だけを使う。

試し方は「結果を入れ替える」: ある開催日から先のレースの結果（着順・タイム・通過順・上がり・オッズ・ラップ）を入れ替えた合成DB から表を作り直し、
その開催日の行の材料が**完全に同じ**（1ビットも違わない）ことを見る。変わってよいのは、研究が材料から外している列だけ:

- そのレースのオッズの列（``ODDS_COLUMNS``）。
- スピード指数の列（``指数_*``・``相手の強さ_*``）。係数を DB の全部の確定成績で当てはめるので、あとのレースの結果で過去の走の指数がわずかに変わる。
  研究の共通の表（252列）には入っていない（長い表と短い表で値が食い違う列として外れる）。
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from 共通 import db
from 合成DB import synth

from yosou.shared.dataset import TrainingData, TrainingPeriod
from yosou.shared.dataset.form_aptitude_assembly import race_day_dataset_builder
from yosou.shared.tests import synthetic_season as season

from 帯狙いの検証2027.cycles.h09_market_residual import ODDS_COLUMNS

#: レースのあとにしか分からない列（出走の表とレースの表）。
_SE_RESULTS = ("入線順位", "確定着順", "走破タイム", "着差コード", "1コーナーでの順位", "2コーナーでの順位", "3コーナーでの順位", "4コーナーでの順位", "単勝オッズ", "単勝人気順",
               "後4ハロンタイム", "後3ハロンタイム", "タイム差", "今回レース脚質判定")
_RA_RESULTS = tuple(name for name in synth.RA_COLUMNS if name.startswith("ラップタイム")) + ("前3ハロン", "前4ハロン", "後3ハロン", "後4ハロン")
#: あとのレースの結果で値が変わると分かっている列の名前の始まり（スピード指数。研究の 252列の外）。
_FIGURE_PREFIXES = ("指数_", "相手の強さ_")


def _day(row: dict[str, str]) -> str:
    return row["開催年"] + row["開催月日"]


def _shuffled(sample: synth.Sample, first_day: str) -> synth.Sample:
    """``first_day``（YYYYMMDD）から先のレースの結果を、同じレースの隣の馬・同じ日から先の隣のレースと入れ替えた行の束。"""
    changed = copy.deepcopy(sample)
    races: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for row in changed.se:
        if _day(row) >= first_day:
            races.setdefault(tuple(row[name] for name in synth.KEY_COLUMNS), []).append(row)
    for rows in races.values():
        values = [{name: row[name] for name in _SE_RESULTS} for row in rows]
        for row, value in zip(rows, values[1:] + values[:1]):
            row.update(value)
    late = [row for row in changed.ra if _day(row) >= first_day]
    values = [{name: row[name] for name in _RA_RESULTS} for row in late]
    for row, value in zip(late, values[1:] + values[:1]):
        row.update(value)
    return changed


@pytest.fixture(scope="module")
def tables(tmp_path_factory: pytest.TempPathFactory) -> tuple[TrainingData, TrainingData, str]:
    """（元の合成DB の表, ある開催日から先の結果を入れ替えた合成DB の表, その開催日）。"""
    sample = season.SeasonBuilder().build()
    period = TrainingPeriod(season.FIRST_RACE_DAY, season.TRAIN_FIRST_DAY, season.VALID_FIRST_DAY, season.TEST_FIRST_DAY)
    cut = min(_day(row) for row in sample.ra if _day(row) >= f"{season.VALID_FIRST_DAY:%Y%m%d}")
    folder: Path = tmp_path_factory.mktemp("leak")
    built = []
    for name, rows in (("before", sample), ("after", _shuffled(sample, cut))):
        with db.open_db(synth.build_db(folder / f"{name}.duckdb", rows)) as con:
            built.append(race_day_dataset_builder(con, folder / f"figures_{name}").build_training_data(period))
    return built[0], built[1], cut


def _changed(one: pd.DataFrame, other: pd.DataFrame) -> set[str]:
    """値が完全には同じでない列の名前。"""
    names = set()
    for name in one.columns:
        if str(one[name].dtype) in ("str", "object", "string", "category"):
            same = bool((one[name].astype(object).fillna("") == other[name].astype(object).fillna("")).all())
        else:
            same = np.array_equal(one[name].to_numpy(dtype=float), other[name].to_numpy(dtype=float), equal_nan=True)
        if not same:
            names.add(name)
    return names


def test_その日から先の結果を入れ替えても_その日の材料は変わらない(tables: tuple[TrainingData, TrainingData, str]) -> None:
    before, after, cut = tables
    rows = (pd.to_datetime(before.ids["開催日"]).dt.strftime("%Y%m%d") == cut).to_numpy()
    assert rows.sum() > 20 and (before.ids["レースID"].to_numpy() == after.ids["レースID"].to_numpy()).all()
    changed = _changed(before.features[rows], after.features[rows])
    # 入れ替えが表に届いていること（そのレースのオッズの列は変わる）
    assert {"単勝オッズ", "人気順位"} <= changed
    unexpected = {name for name in changed if name not in ODDS_COLUMNS and not name.startswith(_FIGURE_PREFIXES)}
    assert unexpected == set()


def test_オッズから作る列は_研究が外す列の一覧に全部入っている(tables: tuple[TrainingData, TrainingData, str]) -> None:
    """本体の表にオッズの列が増えたら、研究が外す列の一覧（``ODDS_COLUMNS``）にも足すこと。名前で外しているので、足し忘れると材料に入る。"""
    names = list(tables[0].features.columns)
    from_odds = {name for name in names if "オッズ" in name or "から見た" in name or name == "人気順位"}
    assert from_odds and from_odds <= set(ODDS_COLUMNS)
