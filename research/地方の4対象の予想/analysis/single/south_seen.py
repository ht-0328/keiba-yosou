"""南関東の、通知の計算と同じ値（決めた方式が保存した盤）で数えるための馬の表。

盤（south/data/seen/horses-K<分>.parquet。作るのは south/seen.py）は、決めた方式が「作る・選ぶ・最後」の期間に判断へ渡した表で、
予想の勝つ確率 p_close・買う時刻の単勝オッズ win・オッズの動きの予想 drift_all が、通知の計算（live/live_south.py）と同じ式で入っている。読むだけで、作り直さない。
通知がレースの型を決めるのに使う勝つ確率（決めた方式が判断に渡した確率。印の比べ/horses-南関東.parquet の p_mix。作るのは summary/top_pick_south.py）も、列 p_kind として足す。
"""

from __future__ import annotations

import pandas as pd

import places

import base  # noqa: E402
import close_value  # noqa: E402

#: 足す列の名前（tally.KIND_CHANCE と同じ）。
KIND_CHANCE = "p_kind"

COLUMNS = ["race_id", "horse_no", "race_date", "win", "p_close", "drift_all", "ran", "finish", "win_payout", "place_payout", "old"]
#: 通知がレースの型を決めるのに使う勝つ確率の置き場（発走 14 分前の形。走った馬だけ）。
KIND_FILE = base.REPORTS / "印の比べ" / f"horses-{base.SOUTH}.parquet"


def shaped(seen: pd.DataFrame) -> pd.DataFrame:
    """盤を、tally.py の馬の表の列にする。オッズが古くて買わないレース（old）の馬は入れない。"""
    table = seen[~seen["old"].astype(bool)].rename(columns={"race_date": "date", "p_close": "p", "drift_all": "drift"}).astype({"horse_no": int}).reset_index(drop=True)
    table[close_value.COLUMN] = close_value.values(table["p"], table["win"], table["drift"], close_value.ANY)
    table["rank"] = table.groupby("race_id")["win"].rank(method="first")
    table["back"], table["refund"] = table["win_payout"].fillna(0.0) / 100.0, ~table["ran"].astype(bool)
    table["place_back"] = table["place_payout"].fillna(0.0) / 100.0
    table["period"] = [places.period_of(base.SOUTH, str(date)[:10]) for date in table["date"]]
    return table.drop(columns=["old", "ran", "win_payout", "place_payout"])


def board(minutes: int = places.MINUTES) -> pd.DataFrame:
    """盤と、通知が型を決めるのに使う勝つ確率（列 tally.KIND_CHANCE。走らなかった馬は空）。"""
    table = shaped(pd.read_parquet(base.REPORTS / "south" / "data" / "seen" / f"horses-K{minutes}.parquet", columns=COLUMNS))
    kind = pd.read_parquet(KIND_FILE, columns=["race_id", "horse_no", "p_mix"]).rename(columns={"p_mix": KIND_CHANCE})
    return table.merge(kind, on=["race_id", "horse_no"], how="left", validate="one_to_one")
