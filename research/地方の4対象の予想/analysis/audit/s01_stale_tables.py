"""南関東: 保存された途中の表（own・frames・買い目）が、もとの表（deck・moves・raw）から作り直したものと同じか（古い表が混ざっていないか）。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/s01_stale_tables.py" 14 12

pipeline.priced は own-*.parquet があれば読むだけで、もとの表より古いかを見ないので、作り直して比べる。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import south_replay as replay  # noqa: E402
import board  # noqa: E402
import chosen  # noqa: E402
import common  # noqa: E402
import forecast  # noqa: E402
import frame_value  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pipeline  # noqa: E402
import setup  # noqa: E402
import terms  # noqa: E402


def gap(left: pd.DataFrame, right: pd.DataFrame, keys: list[str], names: list[str]) -> str:
    both = left.merge(right, on=keys, how="outer", suffixes=("", "_y"), indicator=True)
    return f"行 {len(left):,}/{len(right):,}・片方だけ {(both['_merge'] != 'both').sum()}・差の最大 " + "・".join(f"{name} {np.nanmax(np.abs(both[name] - both[f'{name}_y'])):.1e}" for name in names)


def main() -> None:
    common.lower_priority()
    for offset in map(int, sys.argv[1:]):
        raw = pd.read_parquet(setup.DATA / f"raw-K{offset}.parquet")
        names = [name for name in raw if name.startswith(("all-", "south-"))]
        print(f"K={offset} 先生のずれ: {gap(forecast.predict(offset), raw, ['race_id', 'horse_no'], ['lm', *names])}", flush=True)
        horses = board.build(offset, form=chosen.FORM)
        single = replay.single_priced(horses, offset)
        own = pd.read_parquet(terms.path(offset, chosen.FORM))
        own = own[own["ticket"] == "単勝"]
        print(f"K={offset} 単勝の値付け: {gap(single, own, ['race_id', 'a'], ['p', 'pay', 'ev', 'lqp'])}", flush=True)
        frames = frame_value.table(horses, offset, "作る＋選ぶ", pipeline.weights(offset, horses))
        print(f"K={offset} 枠連の値付け: {gap(frames, pd.read_parquet(setup.DATA / f'frames-{chosen.FORM}-K{offset}.parquet'), ['race_id', 'a', 'b'], ['p', 'ev'])}", flush=True)
        wrong = replay.differ(replay.bets(horses, pipeline.joined(single, frames)), replay.saved(offset))
        print(f"K={offset} 買い目の違うレース: {len(wrong)}", flush=True)


if __name__ == "__main__":
    main()
