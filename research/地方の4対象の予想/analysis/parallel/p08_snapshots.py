"""買う時刻に見えていたオッズの断面のうち、新しい日の分を足す（b03_snapshots.py と同じ部品）。

raw-0B41-最後.parquet の、記録の初日より前の行は変えない。
"""

from __future__ import annotations

import places
import b03_snapshots
import base
import common
import pandas as pd

SPEC = "0B41"
NAMES = ["race_id", "which", "minutes_before", "raw"]


def main() -> None:
    end = places.must_be_parallel()
    common.lower_priority()
    races = b03_snapshots.plan(pd.read_parquet(base.DATA / "races.parquet"), SPEC)
    races = races[(races["date"] >= places.START) & (races["date"] < end)]
    found = pd.DataFrame(b03_snapshots.read((SPEC, list(races[["race_id", "key", "post"]].itertuples(index=False, name=None)))), columns=NAMES)
    path = base.DATA / f"raw-{SPEC}-最後.parquet"
    old = pd.read_parquet(path)
    old = old[old["race_id"].str[:8] < places.START.replace("-", "")]
    pd.concat([old, found], ignore_index=True).to_parquet(path, index=False, compression="zstd")
    print(f"断面: {len(races)} レース・{len(found):,} 行を足した")


if __name__ == "__main__":
    main()
