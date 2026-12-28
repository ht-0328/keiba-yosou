"""南関東の最後の評価が、途中で止まる・取りこぼす原因になりうるレースを、件数だけで数える（成績は出さない）。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/s11_final_traps.py"

- 判断は sold.parquet の印を見るが、精算は直した印（money.really_sold）を見る。印が違うレースで買うと、精算が「発売の無い券種」で止まる。
- 事実の写し（材料のもと）に、その日までの結果が入っているか（結果の抜けた日があると、次の走の材料が古くなる）。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import south_replay as replay  # noqa: E402
import common  # noqa: E402
import decks  # noqa: E402
import money  # noqa: E402
import pandas as pd  # noqa: E402
import setup  # noqa: E402

SPANS = {"作る＋選ぶ": (setup.PERIODS["作る"][0], setup.PERIODS["選ぶ"][1]), "最後": replay.base.PERIODS[setup.TARGET]["最後"]}


def main() -> None:
    common.lower_priority()
    book, flags = money.Book.read(), pd.read_parquet(replay.base.DATA / "sold.parquet")
    facts = pd.read_parquet(common.FACTS, columns=["race_id", "race_date", "venue", "ran", "finish"], filters=[("race_date", ">=", SPANS["作る＋選ぶ"][0])])
    for name, (first, end) in SPANS.items():
        races = decks.south_races(first, end)
        ids = set(races["race_id"])
        both = flags[flags["race_id"].isin(ids)].merge(book.sold, on=["race_id", "ticket"], suffixes=("", "_true"))
        wrong = both[both["sold"] != both["sold_true"]]
        print(f"{name}: 発売の印が精算と違う {wrong.groupby('ticket').size().to_dict()}・枠連を売ったレース {(both[both['ticket'] == '枠連']['sold_true'] == 1).sum():,} / {len(races):,}")
        some = facts[(facts["race_date"].astype(str) >= first) & (facts["race_date"].astype(str) < end) & facts["ran"].astype(bool)]
        empty = some.groupby("race_id")["finish"].count()
        print(f"{name}: 事実の写しの地方の日数 {some['race_date'].nunique()}・最後の日 {some['race_date'].astype(str).max()}・着順が1頭も無いレース {(empty == 0).sum()}・写しに無い南関東のレース {len(ids - set(some['race_id']))}", flush=True)


if __name__ == "__main__":
    main()
