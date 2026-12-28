"""ファイナルの、買う時刻に見えていたオッズ（無い年は確定オッズ = 参考）と、そこから作る市場の材料。

- ``source`` 列: 「買う時刻」か「確定（参考）」。成績は必ず分けて出す。
- 市場の材料の名前（lm・pop_now・lm_gap・pop_gap・mkt）は、今の本番の道具と同じ。学ぶときは確定オッズ、当てるときは買う時刻のオッズで作る。
"""

from __future__ import annotations

import here  # noqa: F401
import numpy as np
import odds
import pandas as pd
import pools

LIVE, FINAL = "買う時刻", "確定（参考）"


def runner_odds(minutes: int, period: str = "作る＋選ぶ", allow_final: bool = True) -> pd.DataFrame:
    """（race_id・horse_no・win・place_low・place_high・source・bracket）。bracket は枠連のオッズに合う勝つ確率（枠連が無ければ単勝の確率）。

    ``minutes`` が 0 なら、全レースを確定オッズにする（参考。買えない）。"""
    horses, frames, _ = odds.live(here.TARGET, period, minutes or 14)
    horses = horses[(horses["win"] > 0) & (minutes > 0)].assign(source=LIVE)
    enough = horses.groupby("race_id")["horse_no"].transform("size") >= 5
    horses = horses[enough]
    if allow_final:
        have = set(horses["race_id"])
        entries = odds.entries(here.TARGET, period)
        rest = entries[~entries["race_id"].isin(have) & (entries["final_win"] > 0) & entries["abnormal"].isin(["0", "4", "3"])]
        place = odds.final("複勝", here.TARGET, period).rename(columns={"a": "horse_no", "odds": "place_low"})[["race_id", "horse_no", "place_low"]]
        rest = rest[["race_id", "horse_no", "final_win"]].rename(columns={"final_win": "win"}).merge(place, on=["race_id", "horse_no"], how="left")
        horses = pd.concat([horses, rest.assign(place_high=np.nan, source=FINAL)], ignore_index=True)
        frames = pd.concat([frames[frames["race_id"].isin(have)], odds.final("枠連", here.TARGET, period).query("race_id not in @have")[["race_id", "a", "b", "odds"]]], ignore_index=True)
    horses = horses.merge(odds.entries(here.TARGET, period)[["race_id", "horse_no", "frame"]], on=["race_id", "horse_no"], how="inner")
    return with_bracket(horses.sort_values(["race_id", "horse_no"]).reset_index(drop=True), frames)


def with_bracket(horses: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    races = horses["race_id"].unique()
    at = {race: index for index, race in enumerate(races)}
    row, column = horses["race_id"].map(at).to_numpy(), horses["horse_no"].to_numpy() - 1
    win, frame = np.zeros((len(races), 18)), np.zeros((len(races), 18), dtype=int)
    win[row, column], frame[row, column] = 1.0 / horses["win"], horses["frame"]
    win /= win.sum(axis=1, keepdims=True)
    table = np.full((len(races), 8, 8), np.nan)
    frames = frames[frames["race_id"].isin(at)]
    table[frames["race_id"].map(at).to_numpy(), frames["a"].to_numpy() - 1, frames["b"].to_numpy() - 1] = frames["odds"].to_numpy()
    strength = pools.strength_from_brackets(table, win, frame)
    known = np.isfinite(table).any(axis=(1, 2))
    horses["share"] = win[row, column]
    horses["bracket"] = np.where(known[row], strength[row, column], win[row, column])
    return horses


def market_columns(table: pd.DataFrame, win: str) -> pd.DataFrame:
    """``win`` の列（単勝オッズ）から、道具と同じ名前の市場の材料を付ける。"""
    out = table.copy()
    share = 1.0 / out[win]
    race = out["race_id"]
    out["mkt"] = share / share.groupby(race).transform("sum")
    out["lm"] = np.log(out["mkt"])
    out["pop_now"] = out.groupby("race_id")[win].rank(method="first")
    out["lm_gap"] = out["lm"] - out["lm"].groupby(race).transform("max")
    out["pop_gap"] = out["pop_m3"] - out["pop_now"]
    out["entropy"] = (-(out["mkt"] * out["lm"])).groupby(race).transform("sum")
    out["top_share"] = out["mkt"].groupby(race).transform("max")
    return out


def finals(table: pd.DataFrame, minutes: int, period: str = "作る＋選ぶ", allow_final: bool = True) -> pd.DataFrame:
    """ファイナルの行に、買う時刻のオッズを付けた表（買う時刻に見えていた馬だけ。レースの順）。"""
    odds_now = runner_odds(minutes, period, allow_final).rename(columns={"win": "odds"})
    part = table[table["is_target"]].drop(columns=["mkt", "lm", "pop_now", "lm_gap", "pop_gap"], errors="ignore")
    out = odds_now.merge(part, on=["race_id", "horse_no"], how="inner")
    out = market_columns(out, "odds")
    return out.sort_values(["race_date", "race_id", "horse_no"]).reset_index(drop=True)
