"""もう見た3期間（作る・選ぶ・最後）の、判断に渡す表をまとめて作り、保存して読む部品（最後の評価のあとの改善研究だけが使う）。

    python seen.py 14 12          # 決めた方式の予想と、その半分ずつの予想（全場だけ・南関東だけ）の3通りを作る

- 最後の評価の期間は、親が開けた記録があるときだけ読む（audit/opened.py。記録は増やさない）。表は、最後の評価が作って残した deck・moves・raw を読むだけで、作り直さない。
- 作ったあとに、決めた方式の買い目が、保存してある買い目（data/bets-南関東-<期間>-K<分>.parquet）と1点も違わないことを確かめる。違えば止まる。
- レースの一覧は、作ったときの対象の区分のまま残す（あとで区分を直しても、この研究の母数は変わらない）。
出力は south/data/seen/（races・horses-K<分>・options-<形>-K<分>）。
"""

from __future__ import annotations

import sys
from functools import lru_cache

import numpy as np
import pandas as pd
import setup

sys.path.insert(0, str(setup.HERE.parent / "audit"))

import opened  # noqa: E402

import backtest  # noqa: E402
import base  # noqa: E402
import board  # noqa: E402
import candidates  # noqa: E402
import chosen  # noqa: E402
import common  # noqa: E402
import frame_value  # noqa: E402
import odds  # noqa: E402
import pipeline  # noqa: E402
import pricing  # noqa: E402

FOLDER = setup.DATA / "seen"
LAST = "最後"
NAMES = ("作る", "選ぶ", LAST)
PERIODS = {name: base.PERIODS[setup.TARGET][name] for name in NAMES}
#: 決めた方式の予想と、その中身の半分ずつ（全場で学んだ3本・南関東で学んだ3本）。
FORMS = (chosen.FORM, *chosen.FORM.split("+"))
SINGLE = ["race_id", "ticket", "a", "b", "p", "ev", "lqp", "lqc", "ll", "lw", "final"]
KEYS = ["race_id", "ticket", "a", "b"]


def period_of(date: pd.Series) -> np.ndarray:
    return np.select([(date >= first) & (date < end) for first, end in PERIODS.values()], list(PERIODS), "前")


def make_races() -> pd.DataFrame:
    table = pd.read_parquet(base.DATA / "races.parquet")
    first, end = PERIODS["作る"][0], PERIODS[LAST][1]
    table = table[(table["target"] == setup.TARGET) & (table["date"] >= first) & (table["date"] < end)].reset_index(drop=True)
    return table.assign(period=period_of(table["date"]))


@lru_cache(maxsize=1)
def races() -> pd.DataFrame:
    """3期間の南関東の全レース（中止も入る。母数から消さない）。"""
    return pd.read_parquet(FOLDER / "races.parquet")


def last_options(offset: int, form: str) -> pd.DataFrame:
    """最後の期間の候補（pipeline.last と同じ作り方。買う時刻の表は、最後の評価が残したものを読む）。"""
    horses, before = board.build(offset, last=LAST, form=form), board.build(offset, form=form)
    learned = pipeline.priced(offset, form, before)
    learned = learned[(learned["ticket"] == "単勝") & (learned["race_date"] < PERIODS[LAST][0])]
    single = candidates.single_rows(horses, candidates.bracket_strength(horses, offset, LAST))
    single = pricing.apply(single, "単勝", pricing.learn(learned, "単勝"))
    return pd.concat([single[SINGLE], frame_value.table(horses, offset, LAST, pipeline.weights(offset, before))], ignore_index=True)


def make_options(offset: int, form: str) -> pd.DataFrame:
    """3期間の候補（単勝は値付けの材料つき、枠連は買う時刻の枠連のオッズつき）。pay は、当たったときの払戻の見込み（倍）。"""
    horses, _ = pipeline.past(offset, form)          # 枠連の候補を、必要なら作り直して保存する
    single = pipeline.priced(offset, form, horses)
    single = single.loc[single["ticket"] == "単勝", SINGLE]
    frames = pd.read_parquet(setup.DATA / f"frames-{form}-K{offset}.parquet")
    table = pd.concat([single, frames, last_options(offset, form)], ignore_index=True).astype({"a": int, "b": int})
    seen = pd.concat([odds.live(setup.TARGET, period, offset)[1] for period in ("作る＋選ぶ", LAST)], ignore_index=True).assign(ticket="枠連").rename(columns={"odds": "live_frame"})
    table = table.merge(seen, on=KEYS, how="left")
    return table.assign(pay=table["ev"] / table["p"])


@lru_cache(maxsize=None)
def options(offset: int, form: str = chosen.FORM) -> pd.DataFrame:
    return pd.read_parquet(FOLDER / f"options-{form}-K{offset}.parquet")


def make_horses(offset: int) -> pd.DataFrame:
    """3期間の盤（1行1頭）。old が真の行は、オッズが古くて買わないレース。"""
    parts = [board.build(offset, last=last, form=chosen.FORM, stale=stale).assign(old=stale) for last in ("", LAST) for stale in (False, True)]
    return pd.concat([part for part in parts if len(part)], ignore_index=True)


@lru_cache(maxsize=None)
def horses(offset: int) -> pd.DataFrame:
    return pd.read_parquet(FOLDER / f"horses-K{offset}.parquet")


@lru_cache(maxsize=None)
def given(offset: int, form: str = chosen.FORM) -> backtest.Inputs:
    """判断（strategy.decide）に渡す表。"""
    table = horses(offset)
    return backtest.inputs(table[~table["old"]], options(offset, form), races(), table[table["old"]])


def saved_bets(offset: int) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(base.DATA / f"bets-{setup.TARGET}-{name}-K{offset}.parquet") for name in NAMES], ignore_index=True)


def confirm(offset: int) -> int:
    """決めた方式の買い目が、保存してある買い目と同じかを確かめ、点数を返す。"""
    made, held = backtest.bets_only(given(offset), races(), chosen.RULE), saved_bets(offset)
    left, right = [set(map(tuple, table[KEYS].astype({"a": int, "b": int}).to_numpy().tolist())) for table in (made, held)]
    if left != right:
        raise ValueError(f"K{offset}: 買い目が保存分と違います（作った {len(left):,} 点・保存 {len(right):,} 点・違い {len(left ^ right):,} 点）")
    return len(left)


def main() -> None:
    common.lower_priority()
    opened.confirm(setup.TARGET)
    FOLDER.mkdir(parents=True, exist_ok=True)
    make_races().to_parquet(FOLDER / "races.parquet", index=False)
    for offset in [int(word) for word in sys.argv[1:]]:
        make_horses(offset).to_parquet(FOLDER / f"horses-K{offset}.parquet", index=False)
        for form in FORMS:
            table = make_options(offset, form)
            table.to_parquet(FOLDER / f"options-{form}-K{offset}.parquet", index=False)
            print(f"K{offset} {form}: 候補 {len(table):,} 組・{table['race_id'].nunique():,} レース", flush=True)
        print(f"K{offset}: 決めた方式の買い目 {confirm(offset):,} 点は、保存分と全部同じ", flush=True)


if __name__ == "__main__":
    main()
