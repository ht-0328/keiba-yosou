"""4対象のレースの、買う時刻に見えていたオッズの断面を、NV-Link の元ファイルから抜き出す。

    uv run python "research/地方の4対象の予想/analysis/b03_snapshots.py" 0B41     # 単勝・複勝・枠連
    uv run python "research/地方の4対象の予想/analysis/b03_snapshots.py" 0B42     # 馬連（取れた分だけ。取得が進んだら流し直す）

- 発走 K 分前に見えていた断面 = 発表時刻が「発走 − K 分」以前で、いちばん新しい発売中の断面。確定の断面（final）は参考用。
- 最後の評価の期間は、別のファイル（名前の後ろに -最後）に分けて書く。読むのは odds.py で、門（final_gate.py）を通さないと読めない。
- **発表された分が手元に届くまで、ふだん約 4 分かかる**（2026-12-28 の監査。年末は 8 分ほど）。発走 10 分前に始める通知が使えるのは 14 分前（K14）、8 分前に始めるなら 12 分前（K12）の発表分。K10 は参考。
- 発走時刻は、はじめの予定の時刻（監査で確かめた。遅れたレースでは、実際の発走までの時間が少し長くなる）。
出力は data/raw-<種別>.parquet（race_id・which・minutes_before・raw）。
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import base  # noqa: E402
import common  # noqa: E402
import raw_odds  # noqa: E402

OFFSETS = (1, 2, 3, 5, 8, 10, 12, 14, 15, 18, 20, 30, 60)
FIRST = "2020-01-01"
WORKERS, CHUNK = 6, 400


def plan(races: pd.DataFrame, spec: str) -> pd.DataFrame:
    races = races[(races["target"] != base.OTHER) & (races["date"] >= FIRST) & races["post_time"].fillna("").str.fullmatch(r"\d{4}")]
    keys = races["race_id"].str[:10] + races["race_id"].str[14:16]
    post = races["post_time"].str[:2].astype(int) * 60 + races["post_time"].str[2:].astype(int)
    out = pd.DataFrame({"race_id": races["race_id"], "date": races["date"], "key": keys, "post": post})
    return out[[(raw_odds.CACHE / key[:4] / f"{spec}{key}.rtd").exists() for key in out["key"]]].reset_index(drop=True)


def read(job: tuple[str, list[tuple[str, str, int]]]) -> list[tuple]:
    common.lower_priority()
    spec, races = job
    rows = []
    for race_id, key, post in races:
        found = raw_odds.records(raw_odds.CACHE / key[:4] / f"{spec}{key}.rtd")
        rows += [(race_id, which, post - at, raw) for which, (at, raw) in raw_odds.choose(found, post, OFFSETS).items()]
    return rows


def main() -> None:
    common.lower_priority()
    spec, started = sys.argv[1], time.perf_counter()
    races = plan(pd.read_parquet(base.DATA / "races.parquet"), spec)
    items = list(races[["race_id", "key", "post"]].itertuples(index=False, name=None))
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = [row for part in pool.map(read, [(spec, items[at:at + CHUNK]) for at in range(0, len(items), CHUNK)]) for row in part]
    table = pd.DataFrame(rows, columns=["race_id", "which", "minutes_before", "raw"])
    last = table["race_id"].str[:8] >= base.FINAL_FROM.replace("-", "")
    for name, part in (("", table[~last]), ("-最後", table[last])):
        part.to_parquet(base.DATA / f"raw-{spec}{name}.parquet", index=False, compression="zstd")
    print(f"{spec}: {len(races):,} レース・{len(table):,} 断面（{time.perf_counter() - started:.0f} 秒）")
    print(table[~last].groupby("which")["minutes_before"].describe(percentiles=[0.5, 0.9])[["count", "min", "50%", "90%", "max"]].to_string())


if __name__ == "__main__":
    main()
