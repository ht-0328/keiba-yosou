"""買う時刻に見えていたオッズ・確定オッズ・レースの一覧を、期間を守って読む部品。

- 期間は「作る」「選ぶ」「作る＋選ぶ」「前」（作るより前。学習用）。「最後」は final_gate を通した対象だけ読める。
- ``live`` が返すのは買う時刻に見えていたものだけ。``final`` は確定オッズで、予想や買い目の入力に使わない（参考と、買う時刻のオッズから確定を当てる学習の答えにだけ使う）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import base
import final_gate
import raw_odds


def span(target: str, period: str) -> tuple[str, str]:
    periods = base.PERIODS[target]
    if period == "前":
        return "2016-01-01", periods["作る"][0]
    if period == "作る＋選ぶ":
        return periods["作る"][0], periods["選ぶ"][1]
    if period == "最後":
        final_gate.check(target)
    return periods[period]


def races(target: str, period: str) -> pd.DataFrame:
    """その対象・期間の全レース（中止も入る。母数から消さない）。"""
    first, end = span(target, period)
    table = pd.read_parquet(base.DATA / "races.parquet")
    return table[(table["target"] == target) & (table["date"] >= first) & (table["date"] < end)].reset_index(drop=True)


def _raw(spec: str, target: str, period: str, which: str) -> pd.DataFrame:
    ids = races(target, period)["race_id"]
    path = base.DATA / f"raw-{spec}{'-最後' if period == '最後' else ''}.parquet"
    return pd.read_parquet(path, filters=[("which", "==", which), ("race_id", "in", list(ids))]).sort_values("race_id").reset_index(drop=True)


def live(target: str, period: str, minutes: int, keep_stale: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """発走 ``minutes`` 分前の（馬の表: race_id・horse_no・win・place_low・place_high、枠連の表: race_id・a・b・odds、レースの表: race_id・age・stale・3つの票数）。

    断面が古すぎる（``base.STALE_MINUTES`` 分を超える）レースは、馬の表と枠連の表に入れない。レースの表には stale = True で残す。
    """
    raw = _raw("0B41", target, period, f"K{minutes}")
    age = raw["minutes_before"] - minutes
    heads = pd.DataFrame({"race_id": raw["race_id"], "age": age, "stale": age > base.STALE_MINUTES})
    totals = raw_odds.parse_o1(raw["raw"])["totals"]
    heads = heads.assign(**{f"votes_{name}": totals[:, at] for at, name in enumerate(("win", "place", "bracket"))})
    if not keep_stale:
        raw = raw[~heads["stale"]].reset_index(drop=True)
    parsed = raw_odds.parse_o1(raw["raw"])
    row, column = np.nonzero(np.isfinite(parsed["win"]))
    horses = pd.DataFrame({"race_id": raw["race_id"].to_numpy()[row], "horse_no": column + 1, **{name: parsed[name][row, column] for name in ("win", "place_low", "place_high")}})
    row, a, b = np.nonzero(np.isfinite(parsed["bracket"]))
    frames = pd.DataFrame({"race_id": raw["race_id"].to_numpy()[row], "a": a + 1, "b": b + 1, "odds": parsed["bracket"][row, a, b]})
    return horses, frames, heads


def live_quinella(target: str, period: str, minutes: int) -> pd.DataFrame:
    """発走 ``minutes`` 分前の馬連（race_id・a・b・odds）。元ファイルをまだ取っていないレースは入らない。"""
    raw = _raw("0B42", target, period, f"K{minutes}")
    raw = raw[raw["minutes_before"] - minutes <= base.STALE_MINUTES].reset_index(drop=True)
    parsed = raw_odds.parse_o2(raw["raw"])
    row, a, b = np.nonzero(np.isfinite(parsed["quinella"]))
    return pd.DataFrame({"race_id": raw["race_id"].to_numpy()[row], "a": a + 1, "b": b + 1, "odds": parsed["quinella"][row, a, b]})


def final(ticket: str, target: str, period: str) -> pd.DataFrame:
    """確定オッズ（race_id・a・b・c・odds）。予想と買い目の入力に使わない。"""
    return pd.read_parquet(base.DATA / f"final-{ticket}.parquet", filters=[("race_id", "in", list(races(target, period)["race_id"]))])


def entries(target: str, period: str) -> pd.DataFrame:
    """出走馬（結果の列も入っている。予想の入力に使ってよいのは、枠番・馬番・馬・騎手・調教師・性齢・負担重量だけ）。"""
    return pd.read_parquet(base.DATA / "entries.parquet", filters=[("race_id", "in", list(races(target, period)["race_id"]))])
