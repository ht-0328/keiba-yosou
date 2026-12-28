"""土台の検算と、比べるもとの成績: 券種ごとの払戻率（全部の組を買ったときの回収率）と、確定の人気どおりに買ったときの成績。

    uv run python "research/地方の4対象の予想/analysis/b04_baseline.py"

- 全部の組を買った回収率は、控除の分だけ 100% より低い所（70〜80%）に来るはず。大きく外れたら、払戻・返還・発売の扱いのどこかが間違っている。
- 「作る＋選ぶ」の期間だけを数える。人気は確定のものなので、買う時刻の成績ではない（参考）。
出力は reports/地方の4対象の予想/04-払戻率の検算.md。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import base  # noqa: E402
import common  # noqa: E402
import money  # noqa: E402
import odds  # noqa: E402


def rates(target: str, ticket: str, book: money.Book) -> list[str]:
    table = odds.final(ticket, target, "作る＋選ぶ")
    races = odds.races(target, "作る＋選ぶ")
    done = set(book.payouts["race_id"])
    if table.empty:
        return [ticket, "発売なし", "－", "－", "－", "－", "－"]
    table = table[table["race_id"].isin(done)]
    table["rank"] = table.groupby("race_id")["odds"].rank(method="first")
    settled = money.settle(table.assign(ticket=ticket, stake=100), book)
    first = settled[settled["rank"] == 1]
    total = settled["paid"].sum() / settled["stake"].sum()
    # 控除率の見積もり: 1÷(1÷オッズの合計)。複勝・ワイドは下限のオッズなので出さない
    implied = (1.0 / (1.0 / table["odds"]).groupby(table["race_id"]).sum()).median() if ticket not in ("複勝", "ワイド") else float("nan")
    return [ticket, f"{table['race_id'].nunique():,} / {races['race_id'].isin(done).sum():,}", f"{len(table) / table['race_id'].nunique():.0f}", common.pct(implied), common.pct(total),
            common.pct((first["paid"] > 0).mean()), common.pct(first["paid"].sum() / first["stake"].sum())]


def main() -> None:
    common.lower_priority()
    book, out = money.Book.read(), ["# 払戻率の検算と、確定の1番人気の組を買ったときの成績（作る＋選ぶの期間）", ""]
    for target in base.TARGETS:
        out += [f"## {target}（{'〜'.join(odds.span(target, '作る＋選ぶ'))}）", "",
                common.table(["券種", "オッズのあるレース / 行われたレース", "組の数", "オッズから見た払戻率", "全部の組を買った回収率", "1番人気の組の的中率", "1番人気の組の回収率"], [rates(target, ticket, book) for ticket in base.TICKETS]), ""]
    (base.REPORTS / "04-払戻率の検算.md").write_text("\n".join(out), encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
