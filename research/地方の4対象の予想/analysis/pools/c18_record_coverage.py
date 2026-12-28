"""発走前のオッズの記録の取れ具合を、レースごとに調べる。毎日の終わりに流す（同じ日をもう一度流すと、その日の分だけ作り直す）。

    uv run python "research/地方の4対象の予想/analysis/pools/c18_record_coverage.py"                       # 記録を始めた日から今日までの、まだ調べていない日と、新しい3日
    uv run python "research/地方の4対象の予想/analysis/pools/c18_record_coverage.py" 20261228              # 1日
    uv run python "research/地方の4対象の予想/analysis/pools/c18_record_coverage.py" 20261201 20261228     # 初日・最終日

- レースの一覧は出馬表から取る（記録が1つも無いレースも、抜けとして数える）。
- 「K 分前の断面」の決め方は raw_odds.choose と同じ。古さは、その発表が「発走 − K 分」の何分前だったか。
- 「取り逃がし」は、時系列（0B41。あとから全部の発表分を取ったもの）にあった、もっと新しい発表分との差（分）。0 なら、いちばん新しい発表分が取れている。
- 「手元にあった時刻」は、その発表分を最初に取った時刻が、発走の何分前だったか。
- 発表から手元に届くまでの時間は、挟み込みで測る。届いた発表分の「取った時刻 − 発表」のいちばん短いものと、取った時点でまだ届いていなかった発表分の「取った時刻 − 発表」のいちばん長いもの。
  ふだんの届く時間は、この2つのあいだのどこか（発表時刻は分までしか書かれていないので、1分ほどの幅がある）。
出力: 記録の取れ具合.csv（レース × K）・記録の発表と届くまで.csv（日ごと）・記録の取れ具合.md。
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pool_paths  # noqa: E402
import base  # noqa: E402
import common  # noqa: E402
import raw_odds  # noqa: E402
from pool_card import RaceCards  # noqa: E402
from pool_layout import LAYOUTS  # noqa: E402
from pool_shelf import COPIES, FIRST_DAY, RecordShelf  # noqa: E402
from pool_slip import OddsSlip  # noqa: E402

MINUTES = (base.MAIN_MINUTES, base.LATE_MINUTES)
HISTORY = "0B41"
#: 発走前のこの分数の中で、発表の間隔を見る。
LATE = 60
#: 発表の間隔の表に出す日数（csv には全部の日が残る）。
SHOWN = 60
#: 日を渡さないときに、もう表にあっても調べ直す日数（レースの途中で流した日を直すため）。
RECENT = 3
RACES, TIMES = pool_paths.REPORT / "記録の取れ具合.csv", pool_paths.REPORT / "記録の発表と届くまで.csv"
VENUES = {"30": "門別", "35": "盛岡", "36": "水沢", "42": "浦和", "43": "船橋", "44": "大井", "45": "川崎", "46": "金沢", "47": "笠松", "48": "名古屋", "50": "園田", "51": "姫路", "54": "高知", "55": "佐賀", "83": "ばんえい"}


def days_of(words: list[str], done: set[str], today: str) -> list[str]:
    """調べる日。``done`` は、もう表にある日。"""
    days = [f"{one:%Y%m%d}" for one in pd.date_range(*((words[0], words[-1]) if words else (FIRST_DAY, today)))]
    return [day for day in days if words or day not in done or day in days[-RECENT:]]


def published(shelf: RecordShelf, race_id: str) -> list[int]:
    """時系列にある、発売中の全部の発表時刻（分）。"""
    records = [record for file in shelf.files(shelf.short(race_id), HISTORY) for record in file.records()]
    return sorted({raw_odds.minute(record) for record in records if chr(record[2]) == raw_odds.MIDDLE} - {None})


def race_rows(race_id: str, post: int, slips: list[OddsSlip], history: list[int]) -> list[dict]:
    """1レースの、K ごとの取れ具合（単勝の入ったレコードの発表時刻で数える）。"""
    seen = RecordShelf.pick(slips, post, MINUTES)
    rows = []
    for minutes in MINUTES:
        board, there = seen.get(minutes), [at for at in history if at <= post - minutes]
        slip = board.slip("単勝") if board else None
        row = {"開催日": race_id[:8], "場": VENUES.get(race_id[8:10], race_id[8:10]), "race_id": race_id, "発走": f"{post // 60:02d}:{post % 60:02d}", "分前": minutes, "断面": len(on_sale(slips))}
        if slip is not None:
            row |= {"発表（発走の何分前）": post - slip.at, "古さ（分）": post - minutes - slip.at, "取り逃がし（分）": there[-1] - slip.at if there else np.nan, "手元にあった時刻（発走の何分前）": round(post - slip.taken_minute(), 1),
                    "出どころ": source(slip.path), "枠単": "枠単" in board.tickets}
        rows.append(row | {"有無": "なし" if slip is None else "古い" if post - minutes - slip.at > base.STALE_MINUTES else "あり"})
    return rows


def source(path: Path) -> str:
    """その断面を最初に取ったファイルの置き場。NV-Link の置き場の分は、記録と通知のどちらが取ったかまでは分からない。"""
    return "記録" if path.suffix == ".gz" else "通知の写し" if path.parent == COPIES else "NV-Link の置き場"


def on_sale(slips: list[OddsSlip]) -> list[OddsSlip]:
    """単勝の入った、発売中の断面。"""
    return [slip for slip in slips if slip.kind == raw_odds.MIDDLE and slip.spec == LAYOUTS["単勝"].spec]


def day_row(day: str, posts: dict[str, int], slips: dict[str, list[OddsSlip]], history: dict[str, list[int]]) -> dict:
    """その日の、発表の間隔と、届くまでの時間の幅。"""
    gaps = [gap for race_id, post in posts.items() for gap in np.diff([at for at in history[race_id] if post - LATE <= at <= post])]
    arrived, waiting = [], []
    for race_id, post in posts.items():
        for slip in on_sale(slips[race_id]):
            taken = slip.taken_minute()
            if post - LATE <= taken <= post:
                arrived.append(taken - slip.at)
                waiting += [taken - at for at in history[race_id] if slip.at < at <= taken][:1]
    return {"開催日": day, "レース": len(posts), "発表の間隔のまん中（分）": np.median(gaps) if gaps else np.nan, "取った回": len(arrived), "届いた中でいちばん早い（分）": round(min(arrived), 1) if arrived else np.nan,
            "まだ届いていない中でいちばん遅い（分）": round(max(waiting) - 1, 1) if waiting else np.nan, "取った時点の発表の古さのまん中（分）": round(float(np.median(arrived)), 1) if arrived else np.nan}


def merge(path: Path, new: pd.DataFrame) -> pd.DataFrame:
    """前の回の表の、同じ日の行を入れかえて書く。"""
    if path.exists():
        old = pd.read_csv(path, dtype={"開催日": str, "race_id": str}, encoding="utf-8-sig")
        new = pd.concat([old[~old["開催日"].isin(new["開催日"])], new])
    new = new.sort_values([name for name in ("開催日", "race_id", "分前") if name in new]).reset_index(drop=True)
    new.to_csv(path, index=False, encoding="utf-8-sig")
    return new


def summary(table: pd.DataFrame) -> pd.DataFrame:
    """場 × K の数。"""
    good = table["有無"] == "あり"
    keys = ["場", "分前"]
    out = table.assign(あり=good, 古い=table["有無"] == "古い", なし=table["有無"] == "なし", 取り逃がしなし=good & (table["取り逃がし（分）"] == 0), 比べられる=good & table["取り逃がし（分）"].notna()).groupby(keys, sort=False).agg(
        レース=("race_id", "size"), あり=("あり", "sum"), 古い=("古い", "sum"), なし=("なし", "sum"), 比べられる=("比べられる", "sum"), 取り逃がしなし=("取り逃がしなし", "sum"))
    part = table[good].groupby(keys, sort=False)
    return out.assign(**{"発表（発走の何分前）のまん中": part["発表（発走の何分前）"].median(), "いちばん古い": part["発表（発走の何分前）"].max(), "手元にあった時刻のまん中": part["手元にあった時刻（発走の何分前）"].median(),
                         "枠単あり": part["枠単"].sum()}).reset_index()


def main() -> None:
    common.lower_priority()
    shelf = RecordShelf()
    cards = RaceCards(shelf)
    done = set(pd.read_csv(TIMES, dtype={"開催日": str}, encoding="utf-8-sig")["開催日"]) if TIMES.exists() else set()
    rows, times = [], []
    for day in days_of(sys.argv[1:], done, f"{date.today():%Y%m%d}"):
        posts = cards.races(day)
        if not posts:
            continue
        slips, history = {race: shelf.slips(race) for race in posts}, {race: published(shelf, race) for race in posts}
        rows += [row for race, post in posts.items() for row in race_rows(race, post, slips[race], history[race])]
        times.append(day_row(day, posts, slips, history))
    if not rows:
        print("調べる日に、出馬表のある日がありません。何も書かずに終わります。")
        return
    table = pd.DataFrame(rows)
    whole, spans = merge(RACES, table), merge(TIMES, pd.DataFrame(times))
    parts = {"今回調べた日": table} | ({"ためた全部の日": whole} if len(whole) > len(table) else {})
    text = "# 発走前のオッズの記録の取れ具合\n"
    for title, part in parts.items():
        text += f"\n## {title}（{part['開催日'].min()}〜{part['開催日'].max()}・{part['開催日'].nunique()} 日・{part['race_id'].nunique():,} レース）\n\n{summary(part).to_markdown(index=False)}\n"
    text += f"\n## 発表の間隔と、届くまで（新しい {SHOWN} 日）\n\n{spans.tail(SHOWN).to_markdown(index=False)}\n"
    (pool_paths.REPORT / "記録の取れ具合.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
