"""南関東のこわす試験3: ある日以後の着順・確定オッズ・払戻を全部でたらめにして、オッズの動き・値付け・枠連の係数・券種の部品の係数を全部作り直しても、その日より前（と、その月）の買い目が変わらないか。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/s04_break_day.py" 14 2025-07-01 [2025-10-01 …]

- こわすもの: 買う時刻の表の答えの列、券種の部品の表の着順と確定オッズ、枠連の確定オッズと払戻。買う時刻のオッズはこわさない。
- 先生のモデル（その年より前だけで学ぶ）は s02、材料の表は s03 で別に見る。
- 作るの買い目の単勝の係数は作るの中で入れ替えて決めてあるので、こわす日は選ぶの期間の中にする。
- こわした月より後の買い目は変わるはず（オッズの動きが、こわした月を学ぶため）。変わったレースの数も出す。
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import south_replay as replay  # noqa: E402
import board  # noqa: E402
import broken  # noqa: E402
import c02_payout_fit as fit  # noqa: E402
import c05_market_fit as market_fit  # noqa: E402
import chosen  # noqa: E402
import common  # noqa: E402
import forecast  # noqa: E402
import frame_value  # noqa: E402
import moves  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pipeline  # noqa: E402
import pool_deck  # noqa: E402
import pool_market  # noqa: E402
import pool_order  # noqa: E402
import pool_payout  # noqa: E402
import setup  # noqa: E402

RESULTS = ["finish", "win_odds", "popularity", "win_payout", "place_payout", "won", "top2", "top3", "final_odds", "drift_rest"]


def spoiled_deck(offset: int, first: str) -> pd.DataFrame:
    """買う時刻の表の、``first`` 以後の答えをこわしたもの。"""
    deck = pd.read_parquet(setup.DATA / f"deck-K{offset}.parquet")
    names = [name for name in RESULTS if name in deck]
    out = broken.shuffled(deck, names, ((deck["race_date"] >= first) & deck["ran"] & deck["final_odds"].notna()).to_numpy())
    return out.assign(drift=np.log(out["final_odds"] / out["win"]))


def spoiled_pool(offset: int, first: str) -> pool_deck.Deck:
    """券種の部品の表の、``first`` 以後の着順と確定オッズを、走った馬どうしで入れ替えたもの。"""
    deck, dice = pool_deck.load(setup.TARGET, offset), np.random.default_rng(7)
    for row in np.flatnonzero(deck.date >= first):
        horses = np.flatnonzero(np.isfinite(deck.final_win[row]) & np.isfinite(deck.finish[row]))
        mixed = dice.permutation(horses)
        deck.finish[row, horses], deck.final_win[row, horses] = deck.finish[row, mixed], deck.final_win[row, mixed]
    return deck


def spoiled_finals(read, first: str):
    """枠連の確定オッズを、``first`` 以後だけレースの中で入れ替えて返す関数。"""
    def reader(*args):
        table = read(*args)
        return broken.shuffled(table, ["odds"], (table["race_id"].str[:8] >= first.replace("-", "")).to_numpy())
    return reader


def pool_models(offset: int, first: str) -> tuple[dict, dict]:
    """こわした表から作り直した、枠連の払戻の係数と、市場の係数（c02・c05 と同じ決まり）。"""
    deck = spoiled_pool(offset, first)
    mine, use, power = np.ones(len(deck.date), dtype=bool), fit.board_of(deck), pool_order.powers()[setup.TARGET]
    kept = fit.final_odds, fit.payout_table
    fit.final_odds, fit.payout_table = spoiled_finals(fit.final_odds, first), spoiled_payouts(fit.payout_table, first)
    try:
        table = fit.combos("枠連", deck, setup.TARGET)
    finally:
        fit.final_odds, fit.payout_table = kept
    x = fit.design("枠連", table, use, power)
    pay = {quarter: {"枠連": fit.learn("枠連", table, x, deck, use, mine, quarter)} for quarter in fit.QUARTERS}
    return pay, market_models(deck, use)


def spoiled_payouts(read, first: str):
    """枠連の払戻の、``first`` 以後の組を、そのレースの 1-1〜8-8 のどれかにでたらめに付け替える。"""
    def reader(*args):
        table, dice = read(*args).copy(), np.random.default_rng(11)
        late = (table["race_id"].str[:8] >= first.replace("-", "")).to_numpy()
        pair = np.sort(dice.integers(1, 9, size=(int(late.sum()), 2)), axis=1)
        for at, name in enumerate("ab"):
            values = table[name].to_numpy(copy=True)
            values[late] = pair[:, at]
            table[name] = values
        table["payout"] = table["payout"].to_numpy(float) * np.where(late, dice.uniform(0.3, 3.0, len(table)), 1.0)
        return table.drop_duplicates(["race_id", "a", "b"])
    return reader


def market_models(deck: pool_deck.Deck, use) -> dict:
    race, horse = np.nonzero(use.strengths["単勝"] > 0)
    x, won = pool_market.columns(use, race, horse), (deck.finish[race, horse] == 1).astype(float)
    single, out = np.bincount(race, weights=won, minlength=len(deck.date)) == 1, {}
    for first in fit.QUARTERS:
        chosen_races = np.flatnonzero((deck.date < first) & single)
        if len(chosen_races) < 60:
            continue
        pick = np.isin(race, chosen_races)
        for name in ("単勝", market_fit.BASIC):
            columns = list(market_fit.SETS[name])
            beta = np.zeros(x.shape[1])
            beta[columns] = fit.fit_share(x[pick][:, columns], np.searchsorted(chosen_races, race[pick]), won[pick], np.ones(len(chosen_races)))
            out.setdefault(first, {})[name] = beta.tolist()
    return out


def spoiled_board(offset: int, first: str) -> pd.DataFrame:
    """こわした表から、オッズの動き・先生の当てはめ・盤を作り直したもの。"""
    return board_from(offset, spoiled_deck(offset, first))


def board_from(offset: int, deck: pd.DataFrame) -> pd.DataFrame:
    """買う時刻の表 ``deck`` から、オッズの動き・先生の当てはめ・盤を作り直したもの（保存分には書かない）。"""
    kept = moves.load, forecast.pd.read_parquet
    moves.load = lambda *_: (deck.assign(venue_cat=deck["venue_cat"].astype("float32")), moves.a09_stage2.feature_sets(deck)["full"])
    try:
        moved = moves.predict(offset, setup.PERIODS["作る"][0], setup.PERIODS["選ぶ"][1])
    finally:
        moves.load = kept[0]
    folder = replay.OUT / f"こわした表-南関東-{os.getpid()}"
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in (("deck", deck), ("moves", moved)):
        table.to_parquet(folder / f"{name}-K{offset}.parquet", index=False)
    real = setup.DATA
    setup.DATA = folder          # forecast と board は、この置き場の deck・moves・raw を読む（保存分は上書きしない）
    try:
        forecast.predict(offset).to_parquet(folder / f"raw-K{offset}.parquet", index=False)
        return board.build(offset, form=chosen.FORM)
    finally:
        setup.DATA = real
        shutil.rmtree(folder)          # 自分がいま作った写しだけを消す


def main() -> None:
    common.lower_priority()
    offset = int(sys.argv[1])
    kept = pool_payout.models, pool_market.models, pool_deck.load
    for first in sys.argv[2:]:
        horses = spoiled_board(offset, first)
        pay, market = pool_models(offset, first)
        pool = spoiled_pool(offset, first)
        pool_payout.models, pool_market.models, pool_deck.load = (lambda *_: pay), (lambda *_: market), (lambda *_: pool.take(np.ones(len(pool.date), dtype=bool)))
        try:
            frames = frame_value.table(horses, offset, "作る＋選ぶ", pipeline.weights(offset, horses))
        finally:
            pool_payout.models, pool_market.models, pool_deck.load = kept
        made, saved = replay.bets(horses, pipeline.joined(replay.single_priced(horses, offset), frames)), replay.saved(offset)
        month = f"{first[:7].replace('-', '')}32"
        same, total = replay.differ(made, saved, month), saved.loc[saved["race_id"].str[:8] < month, "race_id"].nunique()
        after = [race for race in replay.differ(made, saved) if race[:8] >= month]
        rest = saved.loc[saved["race_id"].str[:8] >= month, "race_id"].nunique()
        print(f"K={offset} {first} 以後をこわした: その月の終わりまでの {total:,} レースのうち買い目の違い {len(same)}・その後（保存分で買ったのは {rest:,} レース）の違うレース {len(after):,}", flush=True)


if __name__ == "__main__":
    main()
