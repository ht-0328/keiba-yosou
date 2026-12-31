"""通知の全頭の表に出す、馬ごとの単勝と複勝の期待値（当たる確率 × 確定の払戻の見込み）を、判断の材料に足す。関数だけの部品。

表の「単勝の期待値」に、勝つ確率 × 今のオッズ を出すと、判断が買う馬を選ぶのに使った値（当たる確率 × 確定の払戻の見込み）と食い違う
（今のオッズより高く確定すると見込んだ馬は、表では 1 未満なのに買い目に入る）。それで、表にも判断と同じ作りの値を出す。

- 単勝（``WIN``）: 判断が買う馬を選ぶのに使った値を、そのまま渡す（対象ごとの判断の部品が持っている）。
- 複勝（``PLACE``）: 判断は複勝を買わないので、同じ作りの値をここで作る。当たる確率は判断と同じ着順の見立てから、確定の払戻の見込みは
  券種の部品（pools/pool_payout.py。枠連の値付けと同じ部品）から。買い目には使わない（表に出すだけ）。
- 値を作れなかった列は足さない（通知の側は、列が無ければ今のオッズとの掛け算を出す）。判断は止めない。
"""

from __future__ import annotations

import dataclasses
import sys
from collections.abc import Callable, Mapping
from pathlib import Path

import pandas as pd

POOLS = Path(__file__).resolve().parents[1] / "pools"
if str(POOLS) not in sys.path:
    sys.path.insert(0, str(POOLS))

import base  # noqa: E402
import pool_payout  # noqa: E402
import tickets  # noqa: E402
from material import Material  # noqa: E402

#: 馬の表に足す列の名前（記録の「馬」にも、この名前で入る。読むのは tools/発走前の通知/local4_race_card.py）。
WIN, PLACE = "ev_win", "ev_place"
TICKET = "複勝"
#: 記録に残す名前（値を作れなかったときの理由）。
WIN_NOTE, PLACE_NOTE = "表の単勝の期待値", "表の複勝の期待値"


def field_size(race_id: str, running: int) -> int:
    """複勝の対象（2着までか3着までか）を決める、発売のときの頭数（出走馬の表の行の数。取消の馬も入る）。読めなければ、走る馬の数。"""
    try:
        entered = pd.read_parquet(base.DATA / "entries.parquet", columns=["horse_no"], filters=[("race_id", "==", race_id)])["horse_no"].nunique()
    except Exception:  # noqa: BLE001 — 表に出すだけの値なので、どんな失敗でも判断を止めない
        return running
    return max(int(entered), running)


def place_chance(horses: pd.DataFrame, field: int) -> dict[int, float]:
    """馬番 → 複勝の当たる確率（通知に出す連対率・3着以内率と同じ値）。``field`` 頭が 8 頭以上なら3着以内、5〜7 頭なら2着以内、それより少なければ発売が無いので空。"""
    if field < tickets.PLACE_SOLD_FROM or horses.empty:
        return {}
    column = "p_top3" if field >= tickets.PLACE_THREE_FROM else "p_top2"
    return {int(number): float(p) for number, p in zip(horses["horse_no"], horses[column]) if pd.notna(p)}


def place(chance: Mapping[int, float], live_horses: pd.DataFrame, live_frames: pd.DataFrame | None, frames: Mapping[int, int], target: str, minutes: int, date: str) -> dict[int, float]:
    """馬番 → 複勝の期待値（``chance`` = 複勝の当たる確率 × 確定の払戻の見込み）。作れなければ ``LookupError``。

    ``live_horses``・``live_frames`` は買う時刻の馬の表と枠連の表の、そのレースの行（odds.live）。
    """
    if not chance or live_horses.empty:
        raise LookupError("複勝の当たる確率か、買う時刻のオッズが無い")
    pay = pool_payout.expected_payout(live_horses, live_frames, dict(frames), target, minutes, date, sold=(TICKET,))
    hat = dict(zip(pay["a"].astype(int), pay["payout_hat"].astype(float))) if len(pay) else {}
    if not hat:
        raise LookupError("複勝の払戻の見込みが無い")
    return {int(number): float(p) * hat[int(number)] for number, p in chance.items() if int(number) in hat}


def safely(make: Callable[[], dict[int, float]], notes: dict, name: str) -> dict[int, float]:
    """``make`` の値。失敗したら空で、理由を ``notes`` の ``name`` に残す（表に出すだけの値なので、どんな失敗でも判断を止めない）。"""
    try:
        return make()
    except Exception as error:  # noqa: BLE001
        notes[name] = f"作れなかった（{type(error).__name__}: {error}）"
        return {}


def attach(material: Material, win: Mapping[int, float], placed: Mapping[int, float]) -> Material:
    """馬の表に、単勝と複勝の期待値の列を足す。値の無い馬は空。単勝の値が1つも無ければ、何も足さない（判断が値を付けなかったレース）。"""
    if not win or material.horses.empty:
        return material
    number = material.horses["horse_no"].astype(int)
    columns = {WIN: number.map(dict(win)).astype(float)}
    if placed:
        columns[PLACE] = number.map(dict(placed)).astype(float)
    return dataclasses.replace(material, horses=material.horses.assign(**columns))
