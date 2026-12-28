"""期間を渡すと、判断に渡す表（backtest.Inputs）までを同じ道で作る。作る・選ぶでも、最後の評価でもこれを使う。

- 「作る＋選ぶ」: 単勝の値付けの係数は、作るの中は半年を入れ替え、選ぶには作るで決めたもの（pricing.walk）。枠連の係数は、四半期ごとにそれより前だけで決めたもの（frame_value）。
- 「最後」と、その通し練習（ahead.py）: どちらの係数も、その期間の初日より前の全部で決めたもの。最後の期間は、門（final_gate）が開いていなければ止まる。
"""

from __future__ import annotations

import pandas as pd
import setup

import ahead
import backtest
import base
import board
import candidates
import chosen
import decks
import forecast
import frame_value
import moves
import pricing
import terms


def races_of(period: str) -> pd.DataFrame:
    """その期間の南関東の全レース（中止も入れる。母数から消さない）。"""
    first, end = setup.PERIODS[period] if period in setup.PERIODS else ahead.span(period)
    races = pd.read_parquet(base.DATA / "races.parquet")
    return races[(races["target"] == setup.TARGET) & (races["date"] >= first) & (races["date"] < end)].reset_index(drop=True)


def joined(priced: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    """単勝の候補（pricing）と枠連の候補（frame_value）を1つの表にする。"""
    single = priced.loc[priced["ticket"] == "単勝", ["race_id", *backtest.OPTION]]
    return pd.concat([single, frames[["race_id", *backtest.OPTION]]], ignore_index=True).astype({"a": int, "b": int})


def past(offset: int, form: str = chosen.FORM) -> tuple[pd.DataFrame, pd.DataFrame]:
    """作る＋選ぶの（盤, 単勝と枠連の候補）。枠連の候補は時間がかかるので保存する（盤か枠の部品より古ければ作り直す）。"""
    horses = board.build(offset, form=form)
    path, sources = setup.DATA / f"frames-{form}-K{offset}.parquet", (setup.DATA / f"raw-K{offset}.parquet", setup.HERE / "frame_value.py")
    if not path.exists() or path.stat().st_mtime < max(source.stat().st_mtime for source in sources):
        frame_value.table(horses, offset, "作る＋選ぶ", weights(offset, horses)).to_parquet(path, index=False)
    return horses, joined(priced(offset, form, horses), pd.read_parquet(path))


def priced(offset: int, form: str, horses: pd.DataFrame) -> pd.DataFrame:
    """単勝・枠連・枠単の値付け。保存した表が、もとの予想（raw）より古ければ作り直す。"""
    path = terms.path(offset, form)
    if not path.exists() or path.stat().st_mtime < (setup.DATA / f"raw-K{offset}.parquet").stat().st_mtime:
        pricing.walk(terms.build(horses, offset)).to_parquet(path, index=False)
    return pd.read_parquet(path)


def weights(offset: int, horses: pd.DataFrame) -> dict[str, list[float]]:
    return frame_value.learn(offset, horses[["race_id", "horse_no", "p_close"]])


def make_last(offset: int, name: str) -> None:
    """先の期間の、買う時刻の表・オッズの動き・先生のずれを作って保存する（先生は 2026 年用 = 2025 年までで学んだもの。学び直さない）。"""
    first, end = ahead.span(name)
    decks.make((offset,), last=name)
    moves.predict(offset, first, end, last=name).to_parquet(setup.DATA / f"moves-K{offset}{ahead.ending(name)}.parquet", index=False)
    forecast.predict(offset, last=name).to_parquet(setup.DATA / f"raw-K{offset}{ahead.ending(name)}.parquet", index=False)


def last(offset: int, name: str, form: str = chosen.FORM) -> tuple[pd.DataFrame, pd.DataFrame]:
    """先の期間の（盤, 単勝と枠連の候補）。係数は、単勝も枠連も、その期間の初日より前のレースで決めたもの。"""
    make_last(offset, name)
    horses, before = board.build(offset, last=name, form=form), board.build(offset, form=form)
    learned = priced(offset, form, before)
    learned = learned[(learned["ticket"] == "単勝") & (learned["race_date"] < ahead.span(name)[0])]
    single = candidates.single_rows(horses, candidates.bracket_strength(horses, offset, ahead.odds_period(name)))
    single = pricing.apply(single, "単勝", pricing.learn(learned, "単勝"))
    return horses, joined(single, frame_value.table(horses, offset, ahead.odds_period(name), weights(offset, before)))


def given(offset: int, period: str, form: str = chosen.FORM) -> tuple[backtest.Inputs, pd.DataFrame]:
    """（判断に渡す表, 盤）。``period`` は「作る＋選ぶ」か、先の期間の名前（最後・練習）。"""
    name = "" if period == "作る＋選ぶ" else period
    horses, options = last(offset, name, form) if name else past(offset, form)
    races = races_of(name) if name else pd.concat([races_of(period) for period in setup.PERIODS])
    return backtest.inputs(horses, options, races, board.build(offset, last=name, form=form, stale=True)), horses
