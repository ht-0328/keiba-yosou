"""買う候補の値付け: 券種ごとに「当たる確率」と「当たったときに受け取るオッズの見込み」を出し、掛けて期待値にする。本番・バックテスト共通の純粋な計算。

- 当たる確率 p: 予想（lqp）・締め切りの見立ての単勝の市場（lqc）・枠連の市場（ll）の3つの見方を、レースの中で当たった組をじかに当てる足し算の式で混ぜる。
  枠連の票は、単勝の票と予想のどちらにも無い情報を少し持っている（混ぜると、当たった組の対数尤度が作る・選ぶの両方で上がる）。
- 受け取るオッズの見込み: pair_value.py の式（当たった組だけで学ぶ）。単勝も同じ形（買う時刻の単勝・締め切りの見立て・予想）。
- 係数は券種ごとに確率3つ・オッズ4つだけ。「選ぶ」には「作る」で決めた係数、「作る」の中は半年を入れ替えて決めた係数を使う。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import setup

import a21_softmax
import pair_value
from fitting import fit_weights

VIEWS = {"単勝": ["lqp", "lqc", "ll"], "枠連": ["lqp", "lqc", "ll"], "枠単": ["lqp", "lqc", "ll"]}
PRICE = {"単勝": ["lqc", "lqp", "lw"], "枠連": ["lqc", "lqp", "ll"], "枠単": ["lqc", "lqp", "ll"]}


@dataclass(frozen=True)
class Plan:
    """1つの券種の係数。"""

    view: np.ndarray           # 確率の3つの重み
    price: np.ndarray          # オッズの見込みの4つの係数（切片が先頭）
    extra: float               # 残りの広がりの分の足し


def ordered(rows: pd.DataFrame) -> pd.DataFrame:
    return rows.sort_values(["race_date", "race_id", "a", "b"]).reset_index(drop=True)


def usable(rows: pd.DataFrame, kind: str) -> pd.DataFrame:
    """式の材料がそろっているレースだけ（1つでも欠けた組のあるレースは、確率の合計が合わないので使わない）。"""
    good = np.isfinite(rows[sorted({*VIEWS[kind], *PRICE[kind]})]).all(axis=1)
    return rows[good.groupby(rows["race_id"]).transform("all")]


def learn(rows: pd.DataFrame, kind: str) -> Plan:
    rows = ordered(usable(rows, kind))
    won = (rows["paid"] > 0).astype(float)
    rows = rows[won.groupby(rows["race_id"]).transform("sum") == 1]          # 当たりがちょうど1つのレース
    won = (rows["paid"] > 0).to_numpy(float)
    view = fit_weights(-rows[VIEWS[kind]].to_numpy(float), np.zeros(len(rows)), a21_softmax.race_starts(rows["race_id"]), won, ridge=0.1)
    hit = rows[(won > 0) & rows["final"].notna()]
    x, y = np.column_stack([np.ones(len(hit)), hit[PRICE[kind]].to_numpy(float)]), np.log(hit["final"].to_numpy(float))
    price = np.linalg.lstsq(x, y, rcond=None)[0]
    return Plan(view, price, float(0.5 * (y - x @ price).var()))


def apply(rows: pd.DataFrame, kind: str, plan: Plan) -> pd.DataFrame:
    """当たる確率 p・受け取るオッズの見込み pay・期待値 ev を付ける。"""
    rows = ordered(usable(rows, kind))
    if rows.empty:
        return rows.assign(p=np.nan, pay=np.nan, ev=np.nan)
    p = a21_softmax.group_softmax(-rows[VIEWS[kind]].to_numpy(float) @ plan.view, a21_softmax.race_starts(rows["race_id"]))
    pay = np.exp(np.column_stack([np.ones(len(rows)), rows[PRICE[kind]].to_numpy(float)]) @ plan.price + plan.extra)
    return rows.assign(p=p, pay=pay, ev=p * pay)


def walk(table: pd.DataFrame) -> pd.DataFrame:
    """作る・選ぶの候補全部に、その日を含まない側で決めた係数で値を付ける。"""
    build_end, split, parts = setup.PERIODS["作る"][1], pair_value.SPLIT, []
    for kind in VIEWS:
        some = table[table["ticket"] == kind]
        date = some["race_date"]
        early, late, after = date < split, (date >= split) & (date < build_end), date >= build_end
        parts += [apply(some[use], kind, learn(some[from_], kind)) for use, from_ in ((early, late), (late, early), (after, date < build_end))]
    return pd.concat(parts, ignore_index=True)
