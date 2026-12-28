"""「K 分前に発表されたオッズ」と「K 分前に見えているオッズ」の差が、どのくらい効くかを数える（作る・選ぶの期間だけ）。

    uv run python "research/地方の4対象の予想/analysis/audit/a09_reachable_odds.py"

発表が手元に届くまで約 4 分かかるので、発走 10 分前に始める通知が使えるのは「15〜12 分前の発表分」。K10 との違いを、オッズの動きと、勝ち馬の当たり具合で見る。
出力は画面だけ（結果.md に写す）。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import base  # noqa: E402
import common  # noqa: E402
import numpy as np  # noqa: E402
import odds  # noqa: E402
import pandas as pd  # noqa: E402
from a06_deck_check import share, won_log  # noqa: E402

FROM = "2024-11-01"          # 発表が1分おきになった月から。それより前は、断面そのものが古い
MINUTES = (15, 12, 10, 8)


def moved(old: pd.DataFrame, new: pd.DataFrame, line: float = 1.2) -> float:
    """2つの時刻の単勝が ``line`` 倍より大きく違う馬の割合。"""
    joined = old.merge(new, on=["race_id", "horse_no"], suffixes=("", "_new"))
    return float((np.abs(np.log(joined["win_new"] / joined["win"])) > np.log(line)).mean())


def main() -> None:
    common.lower_priority()
    finish = pd.read_parquet(base.DATA / "entries.parquet", columns=["race_id", "horse_no", "finish"])
    races = pd.read_parquet(base.DATA / "races.parquet", columns=["race_id", "date"])
    late = set(races.loc[races["date"] >= FROM, "race_id"])
    for target in base.TARGETS:
        seen = {}
        for minutes in MINUTES:
            table = pd.concat([odds.live(target, period, minutes)[0] for period in ("作る", "選ぶ")])
            table = table[table["race_id"].isin(late) & (table["win"] > 0)][["race_id", "horse_no", "win"]].merge(finish, on=["race_id", "horse_no"])
            seen[minutes] = table.assign(p=lambda t: share(t["win"], t["race_id"]))
        logs = pd.concat({minutes: won_log(table, "p") for minutes, table in seen.items()}, axis=1).dropna()
        print(target, len(logs), "勝ち馬の対数尤度", logs.mean().round(4).to_dict(), "2割より大きく動いた馬: 15→10分前", f"{moved(seen[15], seen[10]):.1%}", "15→8分前", f"{moved(seen[15], seen[8]):.1%}")


if __name__ == "__main__":
    main()
