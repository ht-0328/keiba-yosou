"""ばんえいの1段目の締め日: 区切りの日以後の行を全部捨ててから学び直し、保存された点数と同じになるか。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/m03_refit.py" <種> <区切りの初日> …
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import banei_replay as replay  # noqa: E402
import n04_ability  # noqa: E402
import pandas as pd  # noqa: E402


def main() -> None:
    seed = int(sys.argv[1])
    table, names = n04_ability.load()
    kept = pd.read_parquet(replay.runs.DATA / f"ability-{seed}.parquet")
    ends = dict(n04_ability.folds())
    for first in sys.argv[2:]:
        models = n04_ability.fit_all(table[table["date"] < first].copy(), names, seed, n04_ability.TREES)
        test = table[(table["date"] >= first) & (table["date"] < ends[first])]
        made = test[["race_id", "horse_no"]].assign(**{kind: model.predict(test[names]) for kind, model in models.items()})
        both = made.merge(kept, on=["race_id", "horse_no"], suffixes=("", "_kept"))
        print(f"種 {seed}・{first}〜: {len(both):,} 頭・違いの最大", {kind: float((both[kind] - both[f'{kind}_kept']).abs().max()) for kind in models}, flush=True)


if __name__ == "__main__":
    main()
