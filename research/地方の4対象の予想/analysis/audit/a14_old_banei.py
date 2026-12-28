"""ばんえいの決めた方式を、古い断面（old_odds.VERSIONS）に当てた買い目を作る。学んだ中身は 14 分前のまま、当てる断面だけを替える。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/a14_old_banei.py"            # 主
    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/a14_old_banei.py" 新しい側   # 参考: 12・10 分前

- 学び方・買い方は banei の部品（n06_stage2・stage2・n07_candidates・n12_blend・backtest・strategy）をそのまま使う。2段目の重みは、月ごとに、それより前の月の 14 分前の断面だけで決める。
- 買う時刻の30分前からの動きも、5分おきに届く版では、届いていた発表だけで作る。
- その時刻で学び直した版は a17_banei_times.py（前からある時刻の表と同じ形）。
出力は audit/古いオッズ/data/買い目-ばんえい-<期間>-<版>.parquet と、標準出力（K14 が保存済みと同じか）。
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "banei")]

import runs  # noqa: E402,F401
import ability  # noqa: E402
import backtest  # noqa: E402
import base  # noqa: E402
import decision  # noqa: E402
import money  # noqa: E402
import n06_stage2  # noqa: E402
import n07_candidates  # noqa: E402
import n12_blend  # noqa: E402
import odds  # noqa: E402
import old_bets  # noqa: E402
import old_odds  # noqa: E402
import opened  # noqa: E402
import pandas as pd  # noqa: E402
import pipeline  # noqa: E402
import stage2  # noqa: E402
import write_guard  # noqa: E402
from evaluate_final import SEEDS  # noqa: E402

ORIGINAL = odds._raw
SEEN, BLIND = False, True


@dataclass(frozen=True)
class Source:
    """期間のまとまりと、その中の期間、買い目を作る最初の月。"""

    period: str
    parts: tuple[str, ...]
    first: str


SOURCES = (Source("作る＋選ぶ", ("作る", "選ぶ"), "2024-01"), Source("最後", ("最後",), base.FINAL_FROM[:7]))


def view(table: pd.DataFrame, blind: bool) -> pd.DataFrame:
    """オッズを使わない形では、オッズから作った列を 0 にする（n06_stage2.walk と同じ）。"""
    return table.assign(now=0.0, place_gap=0.0, move=0.0) if blind else table


def months(table: pd.DataFrame) -> pd.Series:
    return table["date"].dt.strftime("%Y-%m")


def learned(source: Source) -> dict[tuple[bool, str], stage2.Stage2]:
    """（使わない形か, 月）→ その月より前の 14 分前の断面で決めた重み。"""
    deck = n06_stage2.deck(old_odds.LEARNED, SEEDS, source.period)
    month = months(deck)
    return {(blind, name): stage2.Stage2(blind).fit(view(deck, blind)[month < name]) for blind in (SEEN, BLIND) for name in sorted(month.unique()) if name >= source.first}


def applied(deck: pd.DataFrame, models: dict[tuple[bool, str], stage2.Stage2], blind: bool) -> pd.DataFrame:
    month, table = months(deck), view(deck, blind)
    out = pd.concat([model.apply(table[month == name]) for (flag, name), model in models.items() if flag == blind and (month == name).any()], ignore_index=True)
    return out.assign(m=ability.softmax(out["crowd"].to_numpy(), ability.starts_of(out["race_id"].to_numpy()))) if blind else out


def tables(source: Source, minutes: int, models: dict[tuple[bool, str], stage2.Stage2]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """決めた方式の（馬の表, 組の表）。いま差し替えてある断面の、``minutes`` 分前で作る。"""
    deck = n06_stage2.deck(minutes, SEEDS, source.period)
    seen, blind = applied(deck, models, SEEN), applied(deck, models, BLIND)
    parts = [n07_candidates.build(table[n06_stage2.KEEP], minutes, source.period) for table in (seen, blind)]
    return seen, n12_blend.blend(*parts)


def save(source: Source, name: str, horses: pd.DataFrame, table: pd.DataFrame, backup: tuple[pd.DataFrame, pd.DataFrame], book: money.Book) -> None:
    for period in source.parts:
        made, missing = backtest.decisions(period, horses, table, book, backup=backup)
        bets = decision.bet_table(made)
        old_bets.save(base.BANEI, period, name, bets, missing)
        print(f"{name}・{period}: 対象 {len(odds.races(base.BANEI, period))}・買ったレース {bets['race_id'].nunique()}・点数 {len(bets)}・予想できない {len(missing)}", flush=True)
        if name == "K14":
            print("  保存済みとの比べ:", old_bets.check(base.BANEI, period, bets), flush=True)


def main() -> None:
    write_guard.install(old_odds.OUT)
    opened.confirm(base.BANEI)
    book, started = money.Book.read(), time.perf_counter()
    for source in SOURCES:
        odds._raw = ORIGINAL
        models, backup = learned(source), pipeline.blind_backup(source.period, SEEDS, source.first)
        print(f"{source.period}: 学び終えた（{time.perf_counter() - started:.0f} 秒）", flush=True)
        for version in old_odds.wanted(sys.argv[1:]):
            odds._raw = old_odds.OldOdds(version.series)
            save(source, version.name, *tables(source, version.minutes, models), backup, book)
            print(f"  {time.perf_counter() - started:.0f} 秒", flush=True)


if __name__ == "__main__":
    main()
