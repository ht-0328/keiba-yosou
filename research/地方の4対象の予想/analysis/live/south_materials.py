"""南関東の、これから走る1レースの「オッズを使わない材料」を作る: 特徴量の表の行（前の研究の a01_features.build）と、能力の予想（a_*）。

並行記録は、開催のあとに事実表と特徴量の表を全部作り直す（p05_facts・p06_abilities）。本番は発走前なので、同じ部品に、次の事実表を渡す。
- 前の日までの行: 朝の準備が作った事実表（common.FACTS）の、開催日より前の行。
- その日の、もう確定した成績の行: 元DB に届いている分だけ（当日の傾向の材料が、同じ競馬場の前のレースの勝ち馬を見る）。判断するレースの行は入れない。
- 判断するレースの行: 出馬表の行に、速報の馬場状態・馬体重・出走取消と競走除外を重ねたもの（事実表と同じ SQL。tools/共通/facts.py）。結果の列は空にする。
  過去のレースで確かめるとき（確定した行が返る）も、結果の列を、発走前の行と同じ値に消してから渡す。
事実表を1つのファイルに書き直すと数秒かかるので、「前の日までの行」はその日に1回だけ作って置き、判断のたびに、その日の行だけを別のファイルに書いて、
2つを1つのフォルダとして a01_features.build に読ませる。
"""

from __future__ import annotations

import contextlib
import os
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import live_places  # noqa: F401
import base
import common
import places
import a01_features
import a08_deck
import p06_abilities
import south_day_bias
from live_race import LiveRace

from 共通 import facts, keys
from yosou.shared.dataset.announced_weight_applier import AnnouncedWeightApplier
from yosou.shared.repository.announced_going_repository import AnnouncedGoingRepository
from yosou.shared.repository.announced_weight_repository import AnnouncedWeightRepository

FOLDER = places.WORK / "live" / base.SOUTH
KEYS = ["race_id", "horse_no"]
#: 発走前の行での、結果の列の値（空・0・「不明」）。確かめのときに、確定した行をこの形に消す。
EMPTY_AFTER = ("finish", "finish_time", "corner1", "corner2", "corner3", "corner4", "last3f", "win_odds", "popularity", "first_corner_rank", "last3f_rank", "first3f", "last3f_race",
               "first_corner_leader_no", "winner_style", "dm_rank", "tm_rank", "tm_score")
FIXED_AFTER = {"win_payout": 0, "place_payout": 0, "time_diff": 0.0, "last3f_count": 0, "style": "不明", "style_order": 9}
#: 速報（av）のデータ区分（1 出走取消・2 競走除外）→ 確定した成績の異常区分（1 出走取消・3 競走除外）。
AV_CODES = {"1": "1", "2": "3"}
THREADS = 4


def day_folder(day: str) -> Path:
    return FOLDER / day


def past_file(day: str, source: Path | None = None) -> Path:
    """前の日までの事実表（その日に1回だけ作る。もとの事実表が新しくなったら作り直す）。名前に、入っている最後の開催日を入れる（朝の準備が抜けた日に、記録から分かる）。"""
    source = source or common.FACTS
    stamp = source.stat()
    tail = f"{stamp.st_mtime_ns}-{stamp.st_size}.parquet"
    found = sorted(day_folder(day).glob(f"past-*-{tail}"))
    if found:
        return found[0]
    days = [text[:10] for text in pq.read_table(source, columns=["race_date"]).column("race_date").to_pylist()]
    path = day_folder(day) / f"past-{max((text for text in days if text < day), default='なし')}-{tail}"
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    if max(days) < day:          # もとの事実表が、もう前の日までの行だけ（朝の準備のあと）なら、写すだけでよい
        shutil.copy2(source, part)
    else:
        pq.write_table(pq.read_table(source, filters=[("race_date", "<", day)]), part)
    os.replace(part, path)
    drop_old(day)
    return path


def drop_old(day: str) -> None:
    """前の開催日のために置いた「前の日までの事実表」を消す（1日ぶんで 100MB ほどあり、次の日には使わない）。"""
    for path in FOLDER.glob("*/past-*.parquet"):
        if path.parent.name < day:
            path.unlink(missing_ok=True)


def blanked(rows: pd.DataFrame) -> pd.DataFrame:
    """結果の列を、発走前の行と同じ値にする。"""
    out = rows.copy()
    for name in EMPTY_AFTER:
        if name in out:
            out[name] = None
    for name, value in FIXED_AFTER.items():
        if name in out:
            out[name] = value
    return out


def entry_rows(con: duckdb.DuckDBPyConnection, race_id: str) -> pd.DataFrame:
    """判断するレースの出走馬の行（事実表と同じ列）。速報の馬場状態・馬体重・出走取消と競走除外を重ね、結果の列を空にする。"""
    facts.build_entry_facts(con, facts.EntryScope(race_id, AnnouncedGoingRepository(con).read(race_id)))
    rows = con.execute(f"SELECT * FROM {facts.ENTRY_TABLE}").df()
    rows = AnnouncedWeightApplier().apply(rows, AnnouncedWeightRepository(con).read(race_id))
    for horse_no, code in scratches(con, race_id).items():
        rows.loc[rows["horse_no"] == horse_no, ["abnormal", "ran"]] = [code, False]
    return blanked(rows)


def scratches(con: duckdb.DuckDBPyConnection, race_id: str) -> dict[int, str]:
    """速報（av）で走らなくなった馬 → 確定した成績に付くのと同じ異常区分（出走取消は 1、競走除外は 3）。速報が無ければ空。

    前の研究の特徴量の表は、出走取消の馬を顔ぶれから除き、競走除外の馬は残す（買う時刻より前に除外が決まっていた馬も、残して作ってある）。
    学んだときと同じ顔ぶれにするために、ここでも同じに分ける。
    """
    table = facts.optional_relation(con, "av", (*keys.RACE_KEY, "データ区分", "馬番"))
    sql = f"""SELECT TRY_CAST({keys.q('馬番')} AS INTEGER), {keys.q('データ区分')} FROM {table}
              WHERE {keys.rid_expr()} = ? AND {keys.q('データ区分')} IN {keys.sql_list(tuple(AV_CODES))} ORDER BY {keys.q('データ区分')}"""
    return {int(horse_no): AV_CODES[kind] for horse_no, kind in con.execute(sql, [race_id]).fetchall() if horse_no is not None}


def day_rows(con: duckdb.DuckDBPyConnection, race: LiveRace) -> pd.DataFrame:
    """その日の、もう確定した成績の行（判断するレースを除く）。確かめのときは、あとの日の行も落とす。"""
    rows = con.execute(facts.recent_facts_sql(con, race.day)).df()
    return rows[(rows["race_date"].astype(str).str[:10] == race.day) & (rows["race_id"] != race.race_id)]


def today_rows(race: LiveRace) -> pd.DataFrame:
    """その日の事実表の行（確定したほかのレース ＋ 判断するレース）。元DB は、ここで読み取り専用で開いて、すぐ閉じる。"""
    con = duckdb.connect(str(base.NV_COPY), read_only=True)
    try:
        con.execute(f"SET threads = {THREADS}")
        return pd.concat([day_rows(con, race), entry_rows(con, race.race_id)], ignore_index=True)
    finally:
        con.close()


def as_schema(rows: pd.DataFrame, schema: pa.Schema) -> pa.Table:
    """``rows`` を、前の日までの事実表と同じ列・同じ型にする（2つのファイルを1つの表として読むため）。"""
    missing = [name for name in schema.names if name not in rows]
    if missing:
        raise ValueError(f"その日の事実表に無い列: {missing}")
    columns = []
    for field in schema:
        values = rows[field.name]
        if pa.types.is_string(field.type) or pa.types.is_large_string(field.type):
            values = values.astype(object).where(values.notna(), None)
            columns.append(pa.array([None if value is None else str(value)[:10] if field.name == "race_date" else str(value) for value in values], type=field.type))
        else:
            columns.append(pa.Array.from_pandas(values).cast(field.type, safe=False))
    return pa.Table.from_arrays(columns, schema=schema)


@contextlib.contextmanager
def only_this_race(race_id: str) -> Iterator[None]:
    """a01_features.build の間だけ、「レースの中での位置」（relative）を、判断するレースの行だけで計算させる。

    レースの中の平均・散らばり・順位は、そのレースの行だけで決まるので、値は同じ。全部のレースで計算すると 10 秒あまりかかり、使うのは1レースの行だけ。
    ほかのレースの行には、欠損を入れる（使わない）。
    """
    original = a01_features.relative

    def relative(frame: pd.DataFrame, out: dict[str, np.ndarray], names: list[str]) -> None:
        mask = (frame["race_id"] == race_id).to_numpy()
        part = {name: np.asarray(out[name])[mask] for name in names}
        original(frame[mask], part, names)
        for name in set(part) - set(names):
            out[name] = np.full(len(frame), np.nan)
            out[name][mask] = part[name]

    a01_features.relative = relative
    try:
        yield
    finally:
        a01_features.relative = original


def feature_rows(race: LiveRace, rows: pd.DataFrame) -> pd.DataFrame:
    """特徴量の表のうち、判断するレースの行。``rows`` はその日の事実表の行。"""
    past = past_file(race.day)
    folder = day_folder(race.day) / f"facts-{race.race_id}-{os.getpid()}"
    folder.mkdir(parents=True, exist_ok=True)
    try:
        link = folder / "0-past.parquet"
        with contextlib.suppress(FileExistsError):
            os.link(past, link)
        pq.write_table(as_schema(rows, pq.read_schema(past)), folder / "1-today.parquet")
        with contextlib.redirect_stdout(sys.stderr), only_this_race(race.race_id):
            table = a01_features.build(folder)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    return table[table["race_id"] == race.race_id].reset_index(drop=True)


def ability_model(year: int, family: str) -> tuple[lgb.Booster, str]:
    """その年のレースに使う能力のモデルと、その置き場（年/名前）。年が替わって、その年のモデルを朝の準備がまだ学んでいなければ、いちばん新しい年のものを使う。"""
    for some in range(year, year - 3, -1):
        path = p06_abilities.model_path(some, family)
        if path.exists():
            return lgb.Booster(model_str=path.read_text(encoding="utf-8")), f"{some}/{path.name}"
    raise FileNotFoundError(f"能力のモデルがありません: {p06_abilities.model_path(year, family)}")


def with_abilities(rows: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """能力の予想（a_<種類>）を付けた表と、使ったモデルの置き場。年ごとのモデルは、朝の準備（p06_abilities）が学んで置いたもの。"""
    out, used = rows, []
    for family in a08_deck.abilities():
        model, name = ability_model(int(rows["year"].iloc[0]), family)
        out = out.assign(**{f"a_{family}": model.predict(rows[model.feature_name()])})
        used.append(name)
    return out, used


def build(race: LiveRace) -> tuple[pd.DataFrame, list[str], dict[str, object]]:
    """判断するレースの、特徴量の表の行（全部の列）に能力の予想を付けたもの・使った能力のモデルの置き場・その日の前のレースの結果がどこまで届いていたか。出走取消の馬は入らない。"""
    today = today_rows(race)
    rows = feature_rows(race, today)
    if rows.empty:
        raise LookupError(f"{race.race_id}: 出馬表から、特徴量の行を作れませんでした")
    race_no = int(race.race_id[14:16])
    table, used = with_abilities(south_day_bias.filled(rows, today, race_no))
    return table, used, south_day_bias.arrived(today, str(rows["venue_code"].iloc[0]), race_no)
