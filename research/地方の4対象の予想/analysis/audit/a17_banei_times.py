"""ばんえいの「買う時刻の比べ」に、最後の期間を足す（その時刻のオッズで、2段目から学び直す）。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/a17_banei_times.py"

- 作り方と数え方は banei/n17_robust.py の「時刻」と同じ（オッズの古いレースの代わりの印は作らない）。前からある 06-崩れの確かめ-時刻.csv（作る・選ぶだけ）と、同じ所が同じ値になるかを確かめる。
- 混ぜる形（決めた形）の 17・20・22 分前は、学び直しの版の買い目としても保存する（a14 の主の形と比べるため）。
出力は audit/古いオッズ/data/ばんえいの時刻.csv と、買い目-ばんえい-<期間>-K<分>・学び直し.parquet。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import a14_old_banei as kept  # noqa: E402
import backtest  # noqa: E402
import base  # noqa: E402
import decision  # noqa: E402
import money  # noqa: E402
import n17_robust  # noqa: E402
import odds  # noqa: E402
import old_bets  # noqa: E402
import old_odds  # noqa: E402
import opened  # noqa: E402
import pandas as pd  # noqa: E402
import pipeline  # noqa: E402
import runs  # noqa: E402
import write_guard  # noqa: E402
from evaluate_final import FORM, SEEDS  # noqa: E402

MINUTES = (14, 17, 20, 22, 12, 10, 8, 30)
AGAIN = {version.minutes: old_odds.again(version) for version in old_odds.RELEARNED}
KEYS, FILE = ["形", "期間"], "ばんえいの時刻.csv"


def rows_of(minutes: int, form: str, periods: tuple[str, ...], tables: tuple[pd.DataFrame, pd.DataFrame], book: money.Book) -> list[dict]:
    """n17_robust.row と同じ数え方の、期間ごとの1行。"""
    out = []
    for period in periods:
        made, missing = backtest.decisions(period, *tables, book)
        values = backtest.evaluate(form, period, made, missing, book).values
        out.append({"形": f"{minutes} 分前・{form}", "期間": period, **{name: round(values.get(name, float("nan")), 4) for name in n17_robust.ITEMS}})
        print(out[-1], flush=True)
    return out


def save(minutes: int, periods: tuple[str, ...], tables: tuple[pd.DataFrame, pd.DataFrame], backup: tuple[pd.DataFrame, pd.DataFrame], book: money.Book) -> None:
    for period in periods:
        made, missing = backtest.decisions(period, *tables, book, backup=backup)
        old_bets.save(base.BANEI, period, AGAIN[minutes], decision.bet_table(made), missing)


def compared(table: pd.DataFrame) -> str:
    """前からある表と同じ所の、値の違い。"""
    old = pd.read_csv(runs.FOLDER / "06-崩れの確かめ-時刻.csv")
    both = old.merge(table, on=KEYS, suffixes=("_前", "_今回"))
    wrong = {name: int((both[f"{name}_前"] != both[f"{name}_今回"]).sum()) for name in n17_robust.ITEMS}
    return f"前からある表 {len(old)} 行のうち、並べられた {len(both)} 行。値の違う行: { {name: count for name, count in wrong.items() if count} or 'なし'}"


def main() -> None:
    write_guard.install(old_odds.OUT)
    opened.confirm(base.BANEI)
    book, started, rows = money.Book.read(), time.perf_counter(), []
    for source in kept.SOURCES:
        odds._raw = kept.ORIGINAL
        backup = pipeline.blind_backup(source.period, SEEDS, source.first)
        odds._raw = old_odds.OldOdds()
        for minutes in MINUTES:
            made = pipeline.tables(source.period, minutes, SEEDS, source.first)
            for form, tables in made.items():
                rows += rows_of(minutes, form, source.parts, tables, book)
            if minutes in AGAIN:
                save(minutes, source.parts, made[FORM], backup, book)
            print(f"  {source.period}・{minutes} 分前: {time.perf_counter() - started:.0f} 秒", flush=True)
            pd.DataFrame(rows).to_csv(old_odds.DATA / FILE, index=False, encoding="utf-8-sig")
    print(compared(pd.DataFrame(rows)))


if __name__ == "__main__":
    main()
