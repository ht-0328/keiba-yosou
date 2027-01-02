"""入口②: 比べる買い方（docs/01 の 6）を、同じ予算の上限で数える。元DB は読まない。先に prepare.py を回しておく。

    uv run python research/帯狙いの検証2027/compare.py books     # 全レースに買い方を当てて精算する（1年 1分ほど）
    uv run python research/帯狙いの検証2027/compare.py report    # 線を決める期間で線を決め、1日の上限を当てて、年ごとの成績を書く

出るもの（Git 対象外）: ``reports/帯狙い/2027検証/cache/候補_<年>.parquet``・``買い方の比べ.md``・``買ったレース.csv``。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from 帯狙いの検証2027.analysis.blend_weights import BlendWeights  # noqa: E402
from 帯狙いの検証2027.analysis.candidate_builder import CandidateBuilder  # noqa: E402
from 帯狙いの検証2027.analysis.combo_year_cache import ComboYearCache  # noqa: E402
from 帯狙いの検証2027.analysis.comparison_report import ComparisonReport  # noqa: E402
from 帯狙いの検証2027.analysis.paths import CACHE, COMBOS, EXACTA_PAYOUT, HORSES, LAST_YEAR, OUT, UPSET  # noqa: E402
from 帯狙いの検証2027.analysis.race_table import RaceTable  # noqa: E402


def books(years: list[int] | None) -> None:
    weights = BlendWeights(OUT / "重み.json")
    races = RaceTable(HORSES, UPSET, EXACTA_PAYOUT)
    builder, cache = CandidateBuilder(races), ComboYearCache(COMBOS, CACHE)
    for year in years or range(weights.first_year(), LAST_YEAR + 1):
        began = time.time()
        frame = builder.build(cache.load(year), weights.for_year(year))
        frame.to_parquet(CACHE / f"候補_{year}.parquet")
        print(f"{year}: {frame['rid'].nunique()} レース・{len(frame):,} 行（{time.time() - began:.0f} 秒）", flush=True)


def report() -> None:
    races = RaceTable(HORSES, UPSET, EXACTA_PAYOUT)
    candidates = pd.concat([pd.read_parquet(path) for path in sorted(CACHE.glob("候補_*.parquet"))], ignore_index=True)
    text, bought = ComparisonReport(races.frame).write(candidates)
    (OUT / "買い方の比べ.md").write_text(text, encoding="utf-8", newline="\n")
    bought.to_csv(OUT / "買ったレース.csv", index=False, encoding="utf-8-sig")
    print(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["books", "report"])
    parser.add_argument("--years", type=int, nargs="*")
    args = parser.parse_args()
    if args.step == "books":
        books(args.years)
    else:
        report()


if __name__ == "__main__":
    main()
