"""高知ファイナルの本番: 判断するレースの日の事実表（1行 = 1頭。tools/共通/facts.py の列）を、元DB から作って1つのフォルダに置く。

朝の準備が作った事実表の写し（common.FACTS。前の日までの確定した成績）に、次の行を足す。
- 写しに無い日から、判断するレースの日までの、確定した成績の行。その日の行は、高知の、判断するレースより前のレースだけ（当日の傾向の材料になる）。
- 判断するレースの出馬表の行。結果の列は空。馬体重・馬場状態・取消・騎手変更の速報を重ねる（どれも発走の前に発表されるもの）。
過去のレースで確かめるとき（``replay``）は、元DB の行に結果が入っているので、結果の列を出馬表の時点の値に戻してから使う。速報は重ねない
（確定した行に、馬体重・騎手・取消がもう入っている）。
"""

from __future__ import annotations

import shutil
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

import live_places  # noqa: F401
import base
import common
from live_race import LiveRace

from 共通 import codes, facts

KOCHI = "54"
THREADS = 4
#: 結果が出てから入る列 → 出馬表の時点の値（今日の出馬表の行で確かめた値）。
BEFORE_RACE = {
    "first3f": np.nan, "last3f_race": np.nan, "first_corner_no": pd.NA, "corner_count": pd.NA, "corner_laps_over_one": False, "first_corner_rank": pd.NA,
    "popularity": pd.NA, "win_odds": np.nan, "finish": pd.NA, "finish_time": np.nan, "time_diff": 0.0, "corner1": pd.NA, "corner2": pd.NA, "corner3": pd.NA, "corner4": pd.NA,
    "last3f": np.nan, "style": "不明", "win_payout": 0, "place_payout": 0, "style_order": 9, "last3f_rank": pd.NA, "winner_style": None, "last3f_count": 0,
    "first_corner_leader_no": pd.NA, "dm_rank": pd.NA, "tm_rank": pd.NA, "tm_score": np.nan,
}
#: その日の事実表のフォルダに置く、2つのファイルの名前（写しの行・元DB から足す行）。
STORED, EXTRA = "stored.parquet", "extra.parquet"
#: 買う時刻には出走馬に見えていた馬の異常区分（発走除外・競走除外）と、発売の前に抜ける馬の異常区分（出走取消）。
LATE_SCRATCH, SCRATCHED = ("2", "3"), "1"
_RACE = '開催年 || 開催月日 || 競馬場コード || "開催回[第N回]" || "開催日目[N日目]" || レース番号 = ?'
_DAY = "開催年 || 開催月日 || 競馬場コード = ?"
_TRACK_SQL = f'SELECT "馬場状態・ダート" FROM we WHERE {_DAY} ORDER BY データ作成年月日, 発表月日時分'
_WEIGHT_SQL = f'SELECT 馬番, 馬体重, 増減符号, 増減差 FROM "wh__馬体重情報" WHERE {_RACE} ORDER BY _連番'
_SCRATCH_SQL = f"SELECT 馬番 FROM av WHERE {_RACE}"
_JOCKEY_SQL = f"SELECT 馬番, 騎手コード, 騎手名 FROM jc WHERE {_RACE} ORDER BY 発表月日時分"


def stored_last(path: Path | None = None) -> str:
    """事実表の写しに入っている、いちばん新しい開催日（YYYY-MM-DD）。"""
    found = duckdb.connect().execute(f"select max(race_date) from '{(path or common.FACTS).as_posix()}'").fetchone()[0]
    return str(found)[:10]


def first_missing(day: str, last: str) -> str:
    """元DB から読み足す最初の日: 写しの次の日。写しが判断する日まで入っているとき（過去のレースの確かめ）は、判断する日。"""
    return min(day, (date.fromisoformat(last) + timedelta(days=1)).isoformat())


def rows_of(con: duckdb.DuckDBPyConnection, sql: str, key: str) -> list[tuple]:
    """速報の表の行。その表がまだ元DB に無い（1度も取り込んでいない）ときは空。"""
    try:
        return con.execute(sql, [key]).fetchall()
    except duckdb.CatalogException:
        return []


def digits(text: object) -> int | None:
    word = str(text or "").strip()
    return int(word) if word.isdigit() else None


def track_condition(con: duckdb.DuckDBPyConnection, race_id: str) -> str | None:
    """その日に発表された、いちばん新しいダートの馬場状態（1〜4）。発表が無ければ None。"""
    known = [str(value).strip() for (value,) in rows_of(con, _TRACK_SQL, race_id[:10]) if str(value).strip() in codes.TRACK_CONDITION]
    return known[-1] if known else None


def with_results_hidden(rows: pd.DataFrame) -> pd.DataFrame:
    """結果の入った行を、出馬表の時点の行に戻す。発走除外・競走除外の馬は、買う時刻には出走馬だったので、走る馬に戻す。"""
    out = rows.copy()
    for name, value in BEFORE_RACE.items():
        if name in out:
            out[name] = pd.array([pd.NA] * len(out), dtype="Int64") if value is pd.NA else pd.Series([value] * len(out), index=out.index, dtype=object if value is None else None)
    late = out["abnormal"].isin(LATE_SCRATCH)
    out.loc[late, ["abnormal", "abnormal_name"]] = ["0", ""]
    out["ran"] = out["abnormal"] != SCRATCHED
    return out


def with_weights(rows: pd.DataFrame, announced: list[tuple]) -> pd.DataFrame:
    """発表された馬体重と増減を重ねる（読み方は事実表と同じ: 000・999 は発表なし。増減は、符号が + か - のときと、差が 0 のときだけ）。"""
    out = rows.copy()
    for number, weight, sign, change in announced:
        horse, body, diff = digits(number), digits(weight), digits(change)
        if horse is None or body in (None, 0, 999):
            continue
        signed = diff if str(sign).strip() == "+" else -diff if str(sign).strip() == "-" else 0 if diff == 0 else None
        mine = out["horse_no"] == horse
        out.loc[mine, "body_weight"] = body
        if signed is not None and diff is not None:
            out.loc[mine, "weight_change"] = signed
    return out


def with_scratches(rows: pd.DataFrame, numbers: list[tuple]) -> pd.DataFrame:
    """取消・除外が発表された馬を、走らない馬にする。"""
    gone = {digits(number) for (number,) in numbers} - {None}
    out = rows.copy()
    mine = out["horse_no"].isin(gone)
    out.loc[mine, "abnormal"] = SCRATCHED
    out.loc[mine, "ran"] = False
    return out


def with_jockeys(rows: pd.DataFrame, changes: list[tuple]) -> pd.DataFrame:
    """騎手変更の発表を重ねる（同じ馬に何度もあれば、あとの発表）。"""
    out = rows.copy()
    for number, code, name in changes:
        horse, code = digits(number), str(code or "").strip()
        mine = out["horse_no"] == horse
        if horse is None or not code or not mine.any() or (out.loc[mine, "jockey_code"] == code).all():
            continue
        out.loc[mine, ["jockey_code", "jockey", "jockey_change"]] = [code, str(name or "").strip(), "乗り替わり"]
    return out


def entry_rows(con: duckdb.DuckDBPyConnection, race: LiveRace, notes: dict) -> pd.DataFrame:
    """判断するレースの出馬表の行。"""
    condition = None if race.replay else track_condition(con, race.race_id)
    rows = con.execute(f"SELECT * FROM ({facts.facts_sql(con, facts.EntryScope(race.race_id, condition))}) WHERE race_id = '{race.race_id}'").df()
    if rows.empty:
        raise LookupError(f"{race.race_id} の出馬表が元DB にありません")
    if race.replay:
        return with_results_hidden(rows)
    weights, gone, riders = (rows_of(con, sql, race.race_id) for sql in (_WEIGHT_SQL, _SCRATCH_SQL, _JOCKEY_SQL))
    rows = with_jockeys(with_scratches(with_weights(rows, weights), gone), riders)
    notes |= {"馬場状態の発表": condition, "馬体重の入った頭数": int(rows["body_weight"].notna().sum()), "取消の発表": sorted(rows.loc[~rows["ran"], "horse_no"].astype(int).tolist()),
              "騎手変更の発表": len(riders)}
    return rows


def earlier_rows(con: duckdb.DuckDBPyConnection, race: LiveRace, since: str) -> pd.DataFrame:
    """写しに無い日からの、確定した成績の行。判断する日の行は、高知の、判断するレースより前のレースだけ。"""
    rows = con.execute(facts.recent_facts_sql(con, since)).df()
    day, number = rows["race_date"].astype(str).str[:10], rows["race_no"].astype(int)
    before = (day < race.day) | ((day == race.day) & (rows["venue_code"] == KOCHI) & (number < int(race.race_id[14:16])))
    return rows[before & (rows["race_id"] != race.race_id)].reset_index(drop=True)


def cast_list(columns: list[tuple[str, str]]) -> str:
    """足す行を、写しと同じ型にそろえる式（写しの列の並び）。"""
    return ", ".join(f'CAST("{name}" AS {kind}) AS "{name}"' for name, kind in columns)


def gather(stored: Path, extra: pd.DataFrame, since: str, folder: Path) -> Path:
    """写しの ``since`` より前の行（stored.parquet）と、足す行（extra.parquet）を、新しいフォルダに置く。読む側は、フォルダの中の全部のファイルを1つの表として読む。

    写しに ``since`` からの行が無ければ（ふだんの本番）、写しをそのまま写す（1つのファイルに書き直すと 5〜10 秒かかる）。
    あるとき（過去のレースの確かめ）だけ、その行を落として書き直す。
    """
    con = duckdb.connect()
    con.execute(f"SET threads = {THREADS}")
    source = f"'{stored.as_posix()}'"
    columns = [(name, kind) for name, kind, *_ in con.execute(f"DESCRIBE SELECT * FROM {source}").fetchall()]
    missing = [name for name, _ in columns if name not in extra]
    if missing:
        raise ValueError(f"元DB から作った行に、事実表の写しの列が無い: {missing}")
    folder.mkdir(parents=True)
    later = con.execute(f"SELECT count(*) FROM {source} WHERE race_date >= '{since}'").fetchone()[0]
    if later:
        con.execute(f"COPY (SELECT * FROM {source} WHERE race_date < '{since}') TO '{(folder / STORED).as_posix()}' (FORMAT parquet, COMPRESSION snappy)")
    else:
        shutil.copyfile(stored, folder / STORED)
    con.register("extra", extra)
    con.execute(f"COPY (SELECT {cast_list(columns)} FROM extra) TO '{(folder / EXTRA).as_posix()}' (FORMAT parquet, COMPRESSION snappy)")
    con.close()
    return folder


def write(race: LiveRace, folder: Path, notes: dict) -> Path:
    """その日の事実表を ``folder``（まだ無いフォルダ）に置く。``notes`` に、使った材料の記録を足す。"""
    last = stored_last()
    since = first_missing(race.day, last)
    con = duckdb.connect(str(base.NV_COPY), read_only=True)
    try:
        con.execute(f"SET threads = {THREADS}")
        entry, earlier = entry_rows(con, race, notes), earlier_rows(con, race, since)
    finally:
        con.close()
    today = earlier[(earlier["race_date"].astype(str).str[:10] == race.day)]
    notes |= {"事実表の写しの最後の日": last, "元DB から足した確定の行": len(earlier), "その日の高知の、結果の出ている前のレース": int(today["race_id"].nunique()), "出馬表の馬": len(entry)}
    return gather(common.FACTS, pd.concat([earlier, entry], ignore_index=True) if len(earlier) else entry, since, folder)
