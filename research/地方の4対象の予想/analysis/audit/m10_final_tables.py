"""最後の評価のばんえいの、馬の表と組の表を、評価と同じ部品で作り直して監査の置き場に残し、買い目が保存分と同じかを見る（14 分前）。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/m10_final_tables.py"

出力: audit/data/ばんえい-最後-horses.parquet・ばんえい-最後-cand.parquet（単勝・馬連・3連複だけ。使う形と使わない形の p も付ける）
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import banei_replay as replay  # noqa: E402
import broken  # noqa: E402
import opened  # noqa: E402
import pandas as pd  # noqa: E402
import pipeline  # noqa: E402

KEYS = ["race_id", "ticket", "a", "b", "c"]
OUT = replay.base.REPORTS / "audit" / "data"
FIRST = "20260401"


def main() -> None:
    opened.confirm(replay.base.BANEI)
    forms = pipeline.tables("最後", replay.MINUTES, replay.SEEDS)
    horses, table = forms["混ぜる"]
    dark = forms["使わない"][0].rename(columns={"p": "p_blind"})[["race_id", "horse_no", "p_blind"]]
    horses = horses.merge(dark, on=["race_id", "horse_no"], how="left")
    horses.to_parquet(OUT / "ばんえい-最後-horses.parquet", index=False)
    made = replay.decision.bet_table(replay.backtest.decisions("最後", horses, table, replay.money.Book.read())[0])
    kept = pd.read_parquet(replay.base.DATA / f"bets-{replay.base.BANEI}-最後-K{replay.MINUTES}.parquet")
    print(f"作り直した買い目 {len(made)}・保存分 {len(kept)}・違うレース {len(broken.different(made, kept))}", flush=True)
    some = table[(table["race_id"] >= FIRST) & table["ticket"].isin(["単勝", "馬連", "3連複"])]
    for name in ("使う", "使わない"):
        some = some.merge(forms[name][1][[*KEYS, "p"]].rename(columns={"p": f"p_{name}"}), on=KEYS, how="left")
    some.to_parquet(OUT / "ばんえい-最後-cand.parquet", index=False)


if __name__ == "__main__":
    main()
