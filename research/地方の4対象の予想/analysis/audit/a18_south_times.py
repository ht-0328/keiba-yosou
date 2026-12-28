"""南関東の「買う時刻の比べ」に、最後の期間を足す（その時刻のオッズで、動きの予想と値付けを学び直す。south/e15_times.py と同じ形）。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/a18_south_times.py"

- 先に a15_old_south_decks.py で、時刻ごとの表を作っておく。
- 前からある表（south/14-時刻の比べ.md）は、発表の回数の数え方の直し（2026-12-28 20:21）より前の表で作ったもの。ここでは、作る・選ぶも今の作り方で数え直す。
- 形も e15 と同じ: 単勝 = 期待値 1.10 以上の1頭／枠連 = 自分の値付けで期待値 1.10 以上の全部／両方。決めた方式（枠連は券種の担当の見込みで 1.2 以上）とは違うので、成績そのものでなく、時刻による動きを見るための表。
- どのレースも同じ額を賭けたとした回収率（e15 と同じ）。最後の期間の係数は、作る・選ぶの全部で決める。
出力は audit/古いオッズ/data/南関東の時刻.csv と、標準出力（14・12 分前が、研究で保存した表と同じか）。
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import old_south  # noqa: E402
import setup  # noqa: E402
import ahead  # noqa: E402
import base  # noqa: E402
import bench  # noqa: E402
import board  # noqa: E402
import chosen  # noqa: E402
import e15_times  # noqa: E402
import forecast  # noqa: E402
import moves  # noqa: E402
import numpy as np  # noqa: E402
import odds  # noqa: E402
import old_odds  # noqa: E402
import opened  # noqa: E402
import pandas as pd  # noqa: E402
import plans  # noqa: E402
import pricing  # noqa: E402
import settle  # noqa: E402
import terms  # noqa: E402
import write_guard  # noqa: E402

MINUTES = (14, 17, 20, 22, 12, 18, 15, 30, 10, 8, 5, 3, 2, 1)
SAVED = (14, 12)
FOLDER, FILE = old_odds.DATA / "南関東" / "その時刻で学び直し", "南関東の時刻.csv"
SPANS = {name: base.PERIODS[setup.TARGET][name] for name in ("作る", "選ぶ", "最後")}


def linked(minutes: int) -> None:
    """時刻ごとの表（a15）を、同じ名前で自分の置き場から見えるようにする（中身は写さず、同じファイルを指す）。"""
    FOLDER.mkdir(parents=True, exist_ok=True)
    for last in ("", ahead.LAST):
        name = f"deck-K{minutes}{ahead.ending(last)}.parquet"
        (FOLDER / name).unlink(missing_ok=True)
        os.link(old_south.folder_of(old_odds.ALL) / name, FOLDER / name)


def candidates_of(minutes: int, last: str) -> pd.DataFrame:
    """その時刻の表だけで学んだ動きの予想から作った、単勝・枠連・枠単の候補（値付けはまだ）。"""
    first, end = ahead.span(last) if last else (setup.PERIODS["作る"][0], setup.PERIODS["選ぶ"][1])
    moves.predict(minutes, first, end, last=last).to_parquet(setup.DATA / f"moves-K{minutes}{ahead.ending(last)}.parquet", index=False)
    forecast.predict(minutes, last=last).to_parquet(setup.DATA / f"raw-K{minutes}{ahead.ending(last)}.parquet", index=False)
    return terms.build(board.build(minutes, last=last, form=chosen.FORM), minutes, last or "作る＋選ぶ")


def priced(minutes: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """（作る・選ぶの値付け済みの候補, 最後の値付け済みの候補）。"""
    linked(minutes)
    with old_south.moved(FOLDER):
        before, ahead_rows = pricing.walk(candidates_of(minutes, "")), candidates_of(minutes, ahead.LAST)
    held = set(pd.read_parquet(base.DATA / "payouts.parquet", columns=["race_id"])["race_id"])
    ahead_rows = ahead_rows[ahead_rows["race_id"].isin(held)]
    parts = [pricing.apply(ahead_rows[ahead_rows["ticket"] == kind], kind, pricing.learn(before[before["ticket"] == kind], kind)) for kind in ("単勝", "枠連")]
    return before, pd.concat(parts, ignore_index=True)


def totals() -> dict[str, int]:
    """期間ごとの、行われた南関東のレース。"""
    races = pd.read_parquet(base.DATA / "races.parquet")
    held = set(pd.read_parquet(base.DATA / "payouts.parquet", columns=["race_id"])["race_id"])
    races = races[(races["target"] == setup.TARGET) & races["race_id"].isin(held)]
    return {name: int(((races["date"] >= first) & (races["date"] < end)).sum()) for name, (first, end) in SPANS.items()}


def rows_of(minutes: int, table: pd.DataFrame, total: dict[str, int]) -> list[dict]:
    """形 × 期間ごとの成績。"""
    out = []
    winners = table[(table["ticket"] == "単勝") & (table["paid"] > 0)]
    for form in e15_times.FORMS:
        races = plans.by_race(plans.chosen(table, form)).rename(columns={"ret": "paid"})
        for name, (first, end) in SPANS.items():
            part, won = [rows[(rows["race_date"] >= first) & (rows["race_date"] < end)] for rows in (races, winners)]
            days = part.groupby("race_date").agg(stake=("paid", "size"), paid=("paid", "sum")).astype(float)
            low, high = settle.interval(days)
            out.append({"分": minutes, "形": form.name, "期間": name, **bench.cells(part, total[name]), "下": low, "上": high, "点数": float(part["points"].mean()), "単勝の対数尤度": float(np.log(won["p"]).mean())})
    return out


def same_as_saved(minutes: int, table: pd.DataFrame) -> str:
    """研究で保存した値付けの表との、期待値の違い。"""
    keys = ["race_id", "ticket", "a", "b"]
    both = pd.read_parquet(terms.path(minutes, chosen.FORM), columns=[*keys, "ev"]).merge(table[[*keys, "ev"]], on=keys, how="outer", suffixes=("_保存", "_今回"))
    return f"{minutes} 分前: 保存した表と並べて {len(both):,} 組・期待値の違いの最大 {(both['ev_保存'] - both['ev_今回']).abs().max():.2g}・片方だけの組 {int(both[['ev_保存', 'ev_今回']].isna().any(axis=1).sum())}"


def main() -> None:
    write_guard.install(old_odds.OUT)
    opened.confirm(setup.TARGET)
    odds._raw = old_odds.OldOdds()
    total, rows, started = totals(), [], time.perf_counter()
    for minutes in MINUTES:
        before, after = priced(minutes)
        if minutes in SAVED:
            print(same_as_saved(minutes, before), flush=True)
        rows += rows_of(minutes, pd.concat([before, after], ignore_index=True), total)
        pd.DataFrame(rows).to_csv(old_odds.DATA / FILE, index=False, encoding="utf-8-sig")
        for row in rows[-9:]:
            print({name: round(value, 4) if isinstance(value, float) else value for name, value in row.items()}, flush=True)
        print(f"  {time.perf_counter() - started:.0f} 秒", flush=True)


if __name__ == "__main__":
    main()
