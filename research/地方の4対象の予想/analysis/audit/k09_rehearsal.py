"""evaluate_final.py の「最後」の道すじ（練習では通らないところ）が止まらずに動くかの空回し。本物の最後の期間は読まない。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/k09_rehearsal.py"

- 「最後」を、もう見てよい 2025-10-01〜2026-03-31 に置き換えて流す。最後の期間の断面のファイルは開かず、門（final_gate）も呼ばない。記録も残さない。
- 書き出し先は audit の下に変える（kochi の報告と、合算用の買い目には書かない）。
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

import kochi_replay as replay  # noqa: E402
import backtest  # noqa: E402
import evaluate_final  # noqa: E402
import odds  # noqa: E402
import pandas as pd  # noqa: E402

START, REAL_FROM = "2025-10-01", replay.base.FINAL_FROM
OUT = replay.base.REPORTS / "audit" / "data" / "空回し"


def span(target: str, period: str) -> tuple[str, str]:
    return {"前": ("2016-01-01", "2020-01-01"), "作る": ("2020-01-01", "2024-07-01"), "選ぶ": ("2024-07-01", START), "作る＋選ぶ": ("2020-01-01", START), "最後": (START, REAL_FROM)}[period]


def raw(spec: str, target: str, period: str, which: str) -> pd.DataFrame:
    """どの期間も、最後の期間を含まないファイルから読む。"""
    ids = list(odds.races(target, period)["race_id"])
    return pd.read_parquet(replay.base.DATA / f"raw-{spec}.parquet", filters=[("which", "==", which), ("race_id", "in", ids)]).sort_values("race_id").reset_index(drop=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    made = {}
    replay.base.PERIODS[replay.here.TARGET] = {name: span("", name) for name in ("作る", "選ぶ", "最後")}
    replay.base.UNSEEN_FROM[replay.here.TARGET] = "2026-02-01"
    odds.span, odds._raw = span, raw
    replay.here.FINAL_FROM, replay.here.OUT = START, OUT
    replay.here.table_file = lambda end=START: OUT / f"table-{end}.parquet"
    evaluate_final.END = REAL_FROM
    evaluate_final.final_gate = SimpleNamespace(open_once=lambda *_, **__: None)
    backtest.save_for_total = lambda board, bets, period, dates=None: made.update({board.minutes: (board, bets)})
    sys.argv = ["evaluate_final.py", "最後"]
    evaluate_final.main()
    for minutes, (board, bets) in made.items():
        dates = board.races["date"]
        assert dates.max() < REAL_FROM
        print(f"{minutes}分前: 対象 {len(board.races)}（{dates.min()}〜{dates.max()}）・通常 {len(board.normal)}・代替 {len(board.fallback)}・買い目のあるレース {bets['race_id'].nunique()}")
    replay.here.table_file(REAL_FROM).unlink()


if __name__ == "__main__":
    main()
