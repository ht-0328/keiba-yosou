"""馬の過去の走から作る「着順より評価できるか」の材料。

どの列も、そのレースの日より前の走（地方の全競馬場と中央）だけから作る。1走ごとに次を数えて、近い順に 1・3・5 走で平均する。
- 展開の不利: その走で3着以内に来た馬たちの4コーナーの位置と、自分の位置の差（前が残った走で後ろにいた・差しが決まった走で前にいた）。
- 惜しい負け: 着順は4着より後ろだが、勝ち馬との差が 1 秒より小さい。
- 上がりだけは速い負け: 4着より後ろで、上がりの順位が3位以内。
- 人気を裏切った／人気より走った: 人気の順位と着順の差を、頭数で割ったもの。
- 逃げた・途中で下がった: 最初のコーナーで先頭／最初のコーナーから4コーナーまでに下げた割合。
"""

from __future__ import annotations

import duckdb
import pandas as pd

import base
import common

_COLUMNS = ("race_id, race_date, race_no, horse_id, horse_no, field_size, finish, time_diff, first_corner_rank, corner4, last3f_rank, popularity, "
            "distance_m, surface, class_order, ran, carried, condition_order")

_SQL = """
with runs as (
    select {columns}, false as jra from '{local}' where ran and race_date < '{end}'
    union all
    select {columns}, true as jra from '{jra}' where ran and race_date < '{end}'
), kochi as (select distinct horse_id from '{local}' where venue_code = '54' and race_date < '{end}'),
used as (select r.* from runs r semi join kochi k using (horse_id)),
placed as (
    select race_id, avg((corner4 - 1.0) / greatest(field_size - 1, 1)) as placed_c4 from runs
    where finish <= 3 and corner4 > 0 group by race_id
)
select u.*, p.placed_c4 from used u left join placed p using (race_id) order by horse_id, race_date, race_no
"""


def runs(end: str) -> pd.DataFrame:
    """高知を走ったことのある馬の、地方と中央の全部の走（``end`` より前）。"""
    con = duckdb.connect()
    con.execute("set threads = 4; set memory_limit = '6GB'")
    d = con.execute(_SQL.format(columns=_COLUMNS, local=common.FACTS.as_posix(), jra=(base.DATA / "facts-jra.parquet").as_posix(), end=end)).df()
    for name in ("finish", "time_diff", "first_corner_rank", "corner4", "last3f_rank", "popularity", "field_size", "distance_m", "class_order"):
        d[name] = pd.to_numeric(d[name], errors="coerce").astype(float)
    return d


def one_run(d: pd.DataFrame) -> pd.DataFrame:
    """1走ごとの値を付ける。"""
    others = (d["field_size"] - 1).clip(lower=1)
    d["c4"] = (d["corner4"].where(d["corner4"] > 0) - 1) / others
    d["c1"] = (d["first_corner_rank"].where(d["first_corner_rank"] > 0) - 1) / others
    beaten = d["finish"] >= 4
    d["against"] = (d["c4"] - d["placed_c4"]).abs()
    d["against_behind"] = (d["c4"] - d["placed_c4"]).clip(lower=0)
    d["against_front"] = (d["placed_c4"] - d["c4"]).clip(lower=0)
    d["close_loss"] = (beaten & (d["time_diff"] <= 1.0)).astype(float)
    d["fast_loss"] = (beaten & (d["last3f_rank"] <= 3)).astype(float)
    d["beat_pop"] = (d["popularity"] - d["finish"]) / d["field_size"]
    d["led"] = (d["first_corner_rank"] == 1).astype(float)
    d["faded"] = d["c4"] - d["c1"]
    d["placed"] = (d["finish"] <= 3).astype(float)
    d["loss_gap"] = d["time_diff"].clip(lower=-0.5, upper=6.0)
    # 展開の不利を引いた着差（前が残る走で後ろにいた馬ほど、着差を割り引く。1.0 秒は全馬の平均的な傾き）
    d["fair_gap"] = d["loss_gap"] - 1.0 * d["against"]
    return d


MEANS = ("against", "against_behind", "against_front", "close_loss", "fast_loss", "beat_pop", "led", "faded", "loss_gap", "fair_gap", "placed", "c1", "c4")
BESTS = ("loss_gap", "fair_gap")


def materials(end: str) -> pd.DataFrame:
    """（race_id・horse_no）ごとの材料。列の名前は ``g_`` で始まる。"""
    d = one_run(runs(end))
    horse = d.groupby("horse_id", sort=False)
    out = d[["race_id", "horse_no", "jra"]].copy()
    for name in MEANS:
        shifted = horse[name].shift(1)
        out[f"g_{name}_last"] = shifted
        rolled = shifted.groupby(d["horse_id"], sort=False)
        for count in (3, 5):
            out[f"g_{name}_m{count}"] = rolled.rolling(count, min_periods=1).mean().reset_index(level=0, drop=True)
    for name in BESTS:
        shifted = horse[name].shift(1)
        out[f"g_{name}_best5"] = shifted.groupby(d["horse_id"], sort=False).rolling(5, min_periods=1).min().reset_index(level=0, drop=True)
    central = d["jra"].astype(float)
    out["g_jra_runs"] = central.groupby(d["horse_id"], sort=False).cumsum() - central
    placed = central * d["placed"]
    out["g_jra_places"] = placed.groupby(d["horse_id"], sort=False).cumsum() - placed
    best_class = (d["class_order"].where(d["jra"])).groupby(d["horse_id"], sort=False).cummax()
    out["g_jra_class"] = best_class.groupby(d["horse_id"], sort=False).ffill().groupby(d["horse_id"], sort=False).shift(1)
    day = pd.to_datetime(d["race_date"])
    last = day.where(d["jra"]).groupby(d["horse_id"], sort=False).ffill().groupby(d["horse_id"], sort=False).shift(1)
    out["g_jra_days"] = (day - last).dt.days
    return out[~out["jra"]].drop(columns="jra").reset_index(drop=True)
