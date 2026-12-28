"""evaluate_final.py 最後 の道すじの空回し: もう見てある 2026-01〜03 を「最後の期間」に見立てて、門を開けずに端から端まで流す。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/m07_rehearsal.py"

- 門の部品は、この処理の中だけ、何もしない代わりのものに差し替える（本物の open_once は呼ばず、記録も残さない）。読む日付は FINAL_FROM より前だけで、「-最後」の付いたファイルは開かない。
- 書き出しは全部、仮の置き場（audit/空回し）へ。終わったら買い目を保存分と比べて、仮の置き場を消す。
- 1段目の区切り（2026-01-01〜）は保存分と同じなので、道すじが正しければ買い目は完全に同じになる。
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import banei_replay as replay  # noqa: E402
import evaluate_final  # noqa: E402
import final_gate  # noqa: E402
import odds  # noqa: E402
import pandas as pd  # noqa: E402
import saved  # noqa: E402

base, runs = replay.base, replay.runs
FIRST, END = "2026-01-01", "2026-04-01"
PLACE = base.REPORTS / "audit" / "空回し"
KEYS = ["race_id", "ticket", "a", "b", "c", "stake"]
REAL_DATA, REAL_SAVE = base.DATA, saved.save


def prepare() -> None:
    """仮の置き場に、最後の評価の前と同じ状態（区切りより前の1段目の点数と、券種の部品）を作る。"""
    data = PLACE / "data"
    data.mkdir(parents=True, exist_ok=True)
    for path in runs.DATA.glob("pool-*.txt"):
        shutil.copy2(path, data)
    for seed in evaluate_final.SEEDS:
        table = pd.read_parquet(runs.DATA / f"ability-{seed}.parquet")
        table[table["race_id"] < FIRST.replace("-", "")].to_parquet(data / f"ability-{seed}.parquet", index=False)


def seen_raw(spec: str, target: str, period: str, which: str) -> pd.DataFrame:
    """断面は、もう見てよい期間のファイルからだけ読む。"""
    ids = list(odds.races(target, period)["race_id"])
    return pd.read_parquet(REAL_DATA / f"raw-{spec}.parquet", filters=[("which", "==", which), ("race_id", "in", ids)]).sort_values("race_id").reset_index(drop=True)


def save_aside(*args) -> pd.DataFrame:
    base.DATA = PLACE / "data"
    try:
        return REAL_SAVE(*args)
    finally:
        base.DATA = REAL_DATA


def pretend() -> None:
    if END > base.FINAL_FROM:
        raise ValueError("最後の評価の期間には触れない")
    first = base.PERIODS[base.BANEI]["作る"][0]
    base.PERIODS[base.BANEI] = {"作る": (first, "2025-07-01"), "選ぶ": ("2025-07-01", FIRST), "最後": (FIRST, END)}
    base.UNSEEN_FROM[base.BANEI] = "2026-03-01"
    runs.DATA, runs.FOLDER = PLACE / "data", PLACE
    final_gate.open_once = final_gate.check = lambda *args, **kwargs: None
    odds._raw = seen_raw
    saved.save = save_aside


def compare(minutes: int) -> None:
    made = pd.read_parquet(PLACE / "data" / f"bets-{base.BANEI}-最後-K{minutes}.parquet")
    kept = replay.saved(minutes)
    kept = kept[kept["race_id"] >= FIRST.replace("-", "")]
    both = kept[KEYS].merge(made[KEYS], on=KEYS, how="outer", indicator=True)
    print(f"{minutes} 分前: 保存された買い目 {len(kept)}・空回しの買い目 {len(made)}・同じ {(both['_merge'] == 'both').sum()}・違うレース {both.loc[both['_merge'] != 'both', 'race_id'].nunique()}", flush=True)


def main() -> None:
    prepare()
    pretend()
    sys.argv = ["evaluate_final.py", "最後"]
    evaluate_final.main()
    for minutes in (evaluate_final.MINUTES, evaluate_final.SECOND):
        compare(minutes)
    shutil.rmtree(PLACE)


if __name__ == "__main__":
    main()
