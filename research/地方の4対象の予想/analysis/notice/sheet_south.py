"""南関東の判断と材料（south/strategy.py に渡す馬の表）を、通知の Material にする。

南関東の予想が直接出すのは勝つ確率だけ。連対率と3着以内率は、枠連の当たる確率を作るのと同じ着順の部品（pools/pool_order.py）に、その勝つ確率を通して出す。
"""

from __future__ import annotations

import sys
from collections.abc import Collection
from pathlib import Path

import pandas as pd

for folder in (Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[1] / "pools", Path(__file__).resolve().parents[1] / "south"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import base  # noqa: E402
import close_value  # noqa: E402
import decision  # noqa: E402
import pool_order  # noqa: E402
from material import Material  # noqa: E402


def horses_of(part: pd.DataFrame) -> pd.DataFrame:
    """``part`` は1レースの馬の表（horse_no・p・odds・rank）。オッズが古いレースでは、その古い値と順位のまま（発表の時刻を通知に添える）。

    単勝の狙い馬を選ぶ値（close_value.COLUMN。締め切りの見立ての期待値。大井のレースは、今のオッズの期待値）の列があれば、そのまま渡す（単勝の狙い馬を決めるのに使う）。
    """
    order = pool_order.order(part["p"].to_numpy(float), part["horse_no"].astype(int).to_numpy(), base.SOUTH)
    first, second, third = order.sum(axis=(1, 2)), order.sum(axis=(0, 2)), order.sum(axis=(0, 1))
    out = pd.DataFrame({"horse_no": part["horse_no"].astype(int).to_numpy(), "rank": part["rank"].to_numpy(float), "odds": part["odds"].to_numpy(float),
                        "p_win": first, "p_top2": first + second, "p_top3": first + second + third})
    return out.assign(**{close_value.COLUMN: part[close_value.COLUMN].to_numpy(float)}) if close_value.COLUMN in part else out


def material(part: pd.DataFrame, made: decision.Decision, sold: Collection[str]) -> Material:
    return Material(made, horses_of(part), sold)


def check_fresh(minutes: int) -> None:
    """作り置きの表がもとの予想より古ければ止まる（ここから作り直すと、作り直しの途中の担当とぶつかる）。"""
    import chosen
    import setup
    import terms

    raw = (setup.DATA / f"raw-K{minutes}.parquet").stat().st_mtime
    made = (setup.DATA / f"frames-{chosen.FORM}-K{minutes}.parquet", terms.path(minutes, chosen.FORM))
    old = [path.name for path in made if not path.exists() or path.stat().st_mtime < raw]
    if old or made[0].stat().st_mtime < (setup.HERE / "frame_value.py").stat().st_mtime:
        raise RuntimeError(f"南関東の表が作り直しの途中: {old}")


def collect(period: str) -> list[Material]:
    """保存済みの予想から、期間の全レースの判断。推奨度の線は、保存済みの「購入率の線」を使う。"""
    import json
    from dataclasses import replace

    import backtest
    import chosen
    import evaluate
    import pipeline

    minutes = base.MAIN_MINUTES
    check_fresh(minutes)
    lines = json.loads(evaluate.LINES.read_text(encoding="utf-8"))[str(minutes)]
    given = pipeline.given(minutes, "作る＋選ぶ")[0]
    made, missing = backtest.decisions(given, pipeline.races_of(period), replace(chosen.RULE, grades={"A": lines["10%"], "B": lines["30%"], "C": lines["50%"]}))
    print("予想できないレース", len(missing), flush=True)
    return [material(given.horses[one.race_id], one, given.sold[one.race_id]) for one in made]
