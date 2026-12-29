"""南関東の、通知の計算と同じ値（決めた方式が保存した盤）で数えるための馬の表。

盤（south/data/seen/horses-K<分>.parquet。作るのは south/seen.py）は、決めた方式が「作る・選ぶ・最後」の期間に判断へ渡した表で、
予想の勝つ確率 p_close・買う時刻の単勝オッズ win・オッズの動きの予想 drift_all が、通知の計算（live/live_south.py）と同じ式で入っている。読むだけで、作り直さない。
"""

from __future__ import annotations

import pandas as pd

import places

import base  # noqa: E402
import close_value  # noqa: E402

COLUMNS = ["race_id", "horse_no", "race_date", "win", "p_close", "drift_all", "ran", "finish", "win_payout", "old"]


def shaped(seen: pd.DataFrame) -> pd.DataFrame:
    """盤を、tally.py の馬の表の列にする。オッズが古くて買わないレース（old）の馬は入れない。"""
    table = seen[~seen["old"].astype(bool)].rename(columns={"race_date": "date", "p_close": "p", "drift_all": "drift"}).astype({"horse_no": int}).reset_index(drop=True)
    table[close_value.COLUMN] = close_value.values(table["p"], table["win"], table["drift"])
    table["rank"] = table.groupby("race_id")["win"].rank(method="first")
    table["back"], table["refund"] = table["win_payout"].fillna(0.0) / 100.0, ~table["ran"].astype(bool)
    table["period"] = [places.period_of(base.SOUTH, str(date)[:10]) for date in table["date"]]
    return table.drop(columns=["old", "ran", "win_payout"])


def board(minutes: int = places.MINUTES) -> pd.DataFrame:
    return shaped(pd.read_parquet(base.REPORTS / "south" / "data" / "seen" / f"horses-K{minutes}.parquet", columns=COLUMNS))
