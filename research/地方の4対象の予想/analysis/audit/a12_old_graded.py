"""交流重賞の決めた方式を、古い断面（old_odds.VERSIONS）に当てた買い目を作る。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/a12_old_graded.py"            # 主
    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/a12_old_graded.py" 新しい側   # 参考: 12・10 分前

- 買い目は graded/c13_backtest.run（strategy.decide まで）がそのまま作る。差し替えるのは、読む断面だけ。
- この方式の係数と専用の予想は、買う時刻によらない（確定オッズと過去走だけで学ぶ）ので、学び直しの版は無い。
出力は audit/古いオッズ/data/買い目-交流重賞-<期間>-<版>.parquet と、標準出力（K14 が保存済みと同じか・断面の様子・代替の数）。
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "graded")]

import base  # noqa: E402
import c13_backtest as backtest  # noqa: E402
import decision  # noqa: E402
import odds  # noqa: E402
import old_bets  # noqa: E402
import old_odds  # noqa: E402
import opened  # noqa: E402
import write_guard  # noqa: E402

GROUPS = (("作る", "選ぶ"), ("最後",))


def one(version: old_odds.Version) -> None:
    odds._raw = old_odds.OldOdds(version.series, {old_odds.LEARNED: version.minutes})
    for periods in GROUPS:
        bets, _, states, missing = backtest.run(str(old_odds.LEARNED), periods)
        for period in periods:
            ids = set(odds.races(base.GRADED, period)["race_id"])
            part = bets[bets["race_id"].isin(ids)]
            old_bets.save(base.GRADED, period, version.name, part, {race: reason for race, reason in missing.items() if race in ids})
            seen = states[states["period"] == period].groupby("state").size().to_dict()
            print(f"{version.name}・{period}: 対象 {len(ids)}・買い目のあるレース {part['race_id'].nunique()}・代替 {int((part['kind'] == decision.FALLBACK).sum())}・断面 {seen}・買い目を作れない {len(missing)}", flush=True)
            if version.name == "K14":
                print("  保存済みとの比べ:", old_bets.check(base.GRADED, period, part), flush=True)


def main() -> None:
    write_guard.install(old_odds.OUT)
    opened.confirm(base.GRADED)
    for version in old_odds.wanted(sys.argv[1:]):
        one(version)


if __name__ == "__main__":
    main()
