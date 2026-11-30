"""確定オッズで、高配当の買い目の ◎ 入りの組を相手の印で分けて、券種ごと・年ごとの回収率を出す（2020〜2026年）。

    uv run python research/推奨買目のワイド/analysis/final_odds_report.py

予測は予想「高配当の組が当たるかを予想」の年ごとの予測（学習に使っていない年。``reports/高配当の組が当たるかを予想/predictions/``）、
印は同じ予想の馬ごとの表（``horses/2020-2026.parquet``）。買う組は本番と同じ決まり（``HighPayoutRule``。期待値 1.05 以上・1レース1券種 10点まで）。
書く先は Git の対象外の ``reports/推奨買目のワイド/final_odds.md``。1〜2分。
"""

from __future__ import annotations

import sys
from itertools import product
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.path[:0] = [str(PROJECT / "tools"), str(PROJECT / "src"), str(PROJECT / "research")]

from yosou.high_payout_combos import DEFAULT_BANDS, HighPayoutRule  # noqa: E402

from 今週の予想.ticket_rules import HIGH_PAYOUT_MAX_POINTS, HIGH_PAYOUT_VALUE_LINE  # noqa: E402
from 推奨買目のワイド.analysis.partner_marks import MARKED, STRONG, PartnerMarks  # noqa: E402

SOURCE = PROJECT / "reports" / "高配当の組が当たるかを予想"
OUT = PROJECT / "reports" / "推奨買目のワイド" / "final_odds.md"
#: 券種の英名 → 名前（本番で出す4券種）。
TYPES = {"wide": "ワイド", "quinella": "馬連", "exacta": "馬単", "trio": "3連複"}
YEARS = range(2020, 2027)


def picks() -> pd.DataFrame:
    """全部の券種・年の、本番の決まりで選んだ組（◎ の入り方と相手の分け方つき）。払戻は 100円あたりで、外れは 0。"""
    rule = HighPayoutRule(DEFAULT_BANDS, HIGH_PAYOUT_VALUE_LINE, HIGH_PAYOUT_MAX_POINTS)
    marks = PartnerMarks(pd.read_parquet(SOURCE / "horses" / "2020-2026.parquet", columns=["race_id", "horse_no", "mark"]))
    parts = [marks.attach(rule.pick(pd.read_parquet(SOURCE / "predictions" / f"{kind}_{year}.parquet"))).assign(券種=TYPES[kind], 年=year)
             for kind, year in product(TYPES, YEARS)]
    table = pd.concat(parts, ignore_index=True)
    return table.assign(ret=table["payout"].where(table["hit"] > 0, 0.0), day=table["race_id"].astype(str).str[:8])


def rate(frame: pd.DataFrame) -> float:
    return round(float(frame["ret"].sum()) / len(frame), 1) if len(frame) else float("nan")


def by_group(table: pd.DataFrame, days: int) -> pd.DataFrame:
    """券種 × 相手の分け方（◎ 入りの組だけ）の点数・1開催日の点数・的中・回収率・払戻の上位5本を除いた回収率。"""
    rows = [{"券種": kind, "相手": group, "点数": len(part), "1開催日の点数": round(len(part) / days, 1), "的中": int((part["ret"] > 0).sum()),
             "回収率%": rate(part), "上位5本を除く%": round((part["ret"].sum() - part["ret"].nlargest(5).sum()) / len(part), 1)}
            for (kind, group), part in table[table["has_top"]].groupby(["券種", "partner"])]
    return pd.DataFrame(rows)


def by_year(table: pd.DataFrame, days: int) -> pd.DataFrame:
    """券種ごとの、◎ と印の馬だけの組（推奨買目の形）の年ごとの回収率と、1開催日の点数。"""
    chosen = table[table["recommended"]]
    years = chosen.groupby(["券種", "年"]).apply(rate, include_groups=False).unstack("年")
    return years.assign(合計=chosen.groupby("券種").apply(rate, include_groups=False),
                        **{"1開催日の点数": (chosen.groupby("券種").size() / days).round(1)})


def main() -> None:
    table = picks()
    days = table["day"].nunique()
    wide = table[(table["券種"] == "ワイド") & table["has_top"]]
    wide_years = wide.assign(印あり=wide["partner"].isin([STRONG, MARKED])).groupby(["印あり", "年"]).apply(rate, include_groups=False).unstack("年")
    sections = [("券種 × 相手の分け方（◎ 入りの組）", by_group(table, days).to_markdown(index=False)),
                ("◎ と印の馬だけの組の年ごとの回収率（%）", by_year(table, days).to_markdown()),
                ("ワイドの ◎ 入りの組: 相手が印あり（True）と無印か消（False）の年ごとの回収率（%）", wide_years.to_markdown())]
    text = "\n\n".join(f"### {title}\n\n{body}" for title, body in sections)
    note = f"\n\n確定オッズ・1点 100円。開催日 {days} 日（2020〜2026年）。払戻の上位5本は、その区分の全期間で大きい順に5本。\n"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text + note, encoding="utf-8", newline="\n")
    print(text + note)


if __name__ == "__main__":
    main()
