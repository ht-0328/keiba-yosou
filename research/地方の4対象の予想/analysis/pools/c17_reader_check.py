"""発走前のオッズの記録（0B30）の読み取りが正しいかを、別の道から来た値と突き合わせて確かめる。

    uv run python "research/地方の4対象の予想/analysis/pools/c17_reader_check.py" 20261104 20261228      # 初日・最終日（どちらも含む）

1. 同じ発表時刻の時系列（0B41・0B42）と比べる: 単勝・複勝・枠連・馬連の、全部の組のオッズ。同じ分に2回発表されていれば、近いほうと比べる。
2. 記録の中の確定の断面を、元DB の写しの確定オッズと比べる: 9券種の全部の組。
3. 記録の中の確定の断面を、払戻と比べる: 当たった組のオッズ × 100 が、払戻の額と同じか（複勝とワイドは、下限と上限の間に入るか）。
4. 発売中の断面の中のつじつま: 人気順がオッズの順と同じか（ワイドの人気順は票の順で、下限や上限の順とは限らないので、見ない）。
出力: 記録の読み取りの確かめ.md。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pool_paths  # noqa: E402
import base  # noqa: E402
import common  # noqa: E402
import raw_odds  # noqa: E402
from pool_board import OddsBoard  # noqa: E402
from pool_card import FOLDERS  # noqa: E402
from pool_copy import CopyOdds  # noqa: E402
from pool_layout import LAYOUTS, SOLD  # noqa: E402
from pool_shelf import CONFIRMED, RecordShelf  # noqa: E402

LEGS = ["a", "b", "c"]
#: 時系列のデータ種別と、その中の券種。
HISTORY = {"0B41": ("単勝", "複勝", "枠連"), "0B42": ("馬連",)}
#: 発売中と締切のデータ区分、見出しの中の発表時刻の場所。
ON_SALE, HEAD = (raw_odds.MIDDLE, "3"), slice(27, 35)


def days(first: str, last: str) -> list[str]:
    return [f"{day:%Y%m%d}" for day in pd.date_range(first, last)]


def compare(ticket: str, mine: pd.DataFrame, other: pd.DataFrame) -> dict:
    """オッズのある組どうしを比べる。other は a・b・c・odds（複勝とワイドは下限）。"""
    both = mine[mine["state"] == SOLD].merge(other, on=LEGS, how="outer", suffixes=("", "_other"), indicator=True)
    met = both[both["_merge"] == "both"].astype({"odds": float, "odds_other": float})
    return {"券種": ticket, "レース": 1, "両方にある組": len(met), "同じ値": int(np.isclose(met["odds"], met["odds_other"]).sum()), "片方だけの組": int((both["_merge"] != "both").sum())}


def with_history(shelf: RecordShelf, wanted: list[str]) -> list[dict]:
    """同じ発表時刻の 0B41・0B42 との一致。"""
    rows = []
    for race_id in (race for day in wanted for race in shelf.keys(day)):
        mine = [slip for slip in shelf.slips(race_id) if slip.kind in ON_SALE]
        for dataspec, names in HISTORY.items():
            history = [record for file in shelf.files(shelf.short(race_id), dataspec) for record in file.records()]
            for slip in (slip for slip in mine if slip.spec == LAYOUTS[names[0]].spec):
                same = [record for record in history if record[HEAD] == slip.record[HEAD] and record[2] == slip.record[2]]
                for name in names if same else ():
                    layout = LAYOUTS[name]
                    found = [compare(name, layout.table([slip.record]), sold(layout.table([record]))) for record in same]
                    rows.append(max(found, key=lambda row: row["同じ値"]))
    return rows


def sold(table: pd.DataFrame) -> pd.DataFrame:
    return table.loc[table["state"] == SOLD, [*LEGS, "odds"]]


def with_final(confirmed: dict[str, OddsBoard]) -> list[dict]:
    """確定の断面と、元DB の写しの確定オッズの一致。"""
    rows = []
    for ticket in base.TICKETS:
        for race_id, part in CopyOdds().table(ticket, set(confirmed)).groupby("race_id"):
            rows.append(compare(ticket, confirmed[race_id].table(ticket), part[[*LEGS, "odds"]]))
    return rows


def with_payouts(confirmed: dict[str, OddsBoard]) -> list[dict]:
    """確定の断面の、当たった組のオッズと、払戻の額の一致。"""
    paid = pd.concat([pd.read_parquet(folder / "payouts.parquet", filters=[("race_id", "in", sorted(confirmed))]) for folder in FOLDERS if (folder / "payouts.parquet").exists()])
    paid = paid[paid["a"] > 0].drop_duplicates(["race_id", "ticket", *LEGS])
    rows = []
    for (race_id, ticket), part in paid.groupby(["race_id", "ticket"]):
        met = part.merge(confirmed[race_id].table(ticket), on=LEGS)
        low, high, value = met["odds"], met["odds_high"], met["payout"] / 100.0
        rows.append({"券種": ticket, "レース": 1, "当たった組": len(part), "払戻がオッズどおり": int(((value >= low - 0.05) & (value <= high + 0.05)).sum())})
    return rows


def inside(shelf: RecordShelf, wanted: list[str]) -> list[dict]:
    """発売中の断面で、人気順がオッズの順と同じか（オッズが同じ組どうしは、どちらが先でもよい）。"""
    rows = []
    for race_id in (race for day in wanted for race in shelf.keys(day)):
        for slip in (slip for slip in shelf.slips(race_id) if slip.kind == raw_odds.MIDDLE):
            for ticket in (name for name, layout in LAYOUTS.items() if layout.spec == slip.spec and name != "ワイド" and layout.is_sold(slip.record)):
                table = LAYOUTS[ticket].table([slip.record])
                table = table[table["state"] == SOLD].sort_values(["rank", "odds"])
                rows.append({"券種": ticket, "断面": 1, "組": len(table), "人気順とオッズの順が逆の組": int((np.diff(table["odds"]) < -1e-9).sum())})
    return rows


def total(rows: list[dict]) -> pd.DataFrame:
    table = pd.DataFrame(rows)
    return table.groupby("券種", sort=False).sum().reindex([name for name in base.TICKETS if name in set(table["券種"])]).reset_index() if len(table) else table


def main() -> None:
    common.lower_priority()
    first, last = sys.argv[1:3]
    wanted, shelf = days(first, last), RecordShelf()
    races = [race for day in wanted for race in shelf.keys(day)]
    confirmed = {race: OddsBoard({slip.spec: slip for slip in found}) for race in races if (found := [slip for slip in shelf.slips(race) if slip.kind in CONFIRMED])}
    parts = {
        "1. 同じ発表時刻の時系列（0B41・0B42）との一致（発売中と締切の断面。レースの列は断面の数）": with_history(shelf, wanted),
        "2. 確定の断面と、元DB の写しの確定オッズの一致": with_final(confirmed),
        "3. 確定の断面の当たった組と、払戻の一致（4対象のレースだけ。同着のレースは、払戻がオッズと違ってよい）": with_payouts(confirmed),
        "4. 発売中の断面の、人気順とオッズの順": inside(shelf, wanted),
    }
    text = f"# 発走前のオッズの記録の、読み取りの確かめ\n\n{first}〜{last} の記録 {len(races):,} レース（うち確定の断面があるレース {len(confirmed):,}）。\n"
    for title, rows in parts.items():
        text += f"\n## {title}\n\n{total(rows).to_markdown(index=False)}\n"
    (pool_paths.REPORT / "記録の読み取りの確かめ.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
