"""並行記録の台帳の買い目に、買う時刻に実際に見えていたオッズ（記録の 0B30。枠単も入る）を突き合わせて、別の表に残す。台帳は読むだけで、書き換えない。

    uv run python "research/地方の4対象の予想/analysis/pools/c20_ledger_odds.py"                    # 並行記録/台帳.csv
    uv run python "research/地方の4対象の予想/analysis/pools/c20_ledger_odds.py" <台帳のファイル> <出力のフォルダ>

- 台帳の「分前」（決めた方式と候補は 14 と 12、今の方式は 10）ごとに、発表時刻が「発走 − その分」以前で、いちばん新しい断面を使う。
- 見積もりは、同じ断面の単勝・複勝・枠連から、共通の部品（pool_payout）で作ったもの（c19 がためた分）。方式が判断に使った見込みとは限らない。c19 を先に流す。14 と 12 以外の分前には無い。
- 台帳がまだ無ければ、その旨を出して終わる（何も書かない）。
- 流すたびに、台帳の全部の行で表を作り直す。前の回に実際のオッズが付いていた行は、元のファイルが上書きされて無くなっても、前の値を残す。
状態: あり／無投票（票が無くオッズが出ていない）／取消／組なし（その組番がその券種に無い）／発売なし（その券種が売られていない）／記録なし（その時刻までの断面が無い）／古い（発表が、買う時刻よりさらに 20 分を超えて前。オッズは付ける）
出力: 台帳の買い目の実際のオッズ.csv・台帳の買い目の実際のオッズ.md（券種ごとの数）。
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
from c19_live_vs_estimate import STORE  # noqa: E402
from pool_board import OddsBoard  # noqa: E402
from pool_card import RaceCards  # noqa: E402
from pool_final import FinalOdds  # noqa: E402
from pool_layout import SOLD  # noqa: E402
from pool_shelf import RecordShelf  # noqa: E402

LEDGER, NAME = common.PARALLEL_WORK.parent / "台帳.csv", "台帳の買い目の実際のオッズ"
LEGS = ["a", "b", "c"]
#: 台帳の1点を見分ける列と、この表に写す列。
KEY = ["方式", "対象", "分前", "race_id", "券種", *LEGS]
COPIED = ["方式", "対象", "分前", "race_id", "開催日", "種類", "推奨度", "券種", *LEGS, "金額"]
ADDED = ["状態", "実際のオッズ", "上限", "発表（発走の何分前）", "手元にあった時刻（発走の何分前）", "ファイル"]
FINAL = "確定オッズ"
#: c19 がためた表の列 → この表の列。
GUESS = {"hat": "見積もり（確定オッズ）", "payout_hat": "払戻の見込み"}
NONE, STALE, NOT_SOLD, NO_COMBO = "記録なし", "古い", "発売なし", "組なし"


def read_ledger(path: Path) -> pd.DataFrame:
    """台帳の、買い目のある行だけ。"""
    table = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    table = table[table["券種"] != ""].reset_index(drop=True)
    return table.astype({"分前": int, **{name: int for name in LEGS}, "金額": int})[COPIED]


def combination(ticket: str, numbers: list[int]) -> tuple[int, int, int]:
    """記録の表と同じ並びの組番（順番の無い券種は小さい順。使わない所は 0）。"""
    used = numbers[:base.SIZE[ticket]]
    used = sorted(used) if ticket in base.UNORDERED else used
    return tuple(used + [0] * (3 - len(used)))


def look(board: OddsBoard | None, ticket: str, numbers: list[int], post: int, minutes: int) -> dict:
    """1点の、買う時刻に見えていたオッズ。"""
    slip = board.slip(ticket) if board else None
    if slip is None:
        return {"状態": NONE}
    out = {"発表（発走の何分前）": post - slip.at, "手元にあった時刻（発走の何分前）": round(post - slip.taken_minute(), 1), "ファイル": slip.path.name}
    table = board.table(ticket)
    if not len(table):
        return out | {"状態": NOT_SOLD}
    row = table[(table[LEGS] == combination(ticket, numbers)).all(axis=1)]
    if not len(row):
        return out | {"状態": NO_COMBO}
    found = row.iloc[0]
    state = STALE if found["state"] == SOLD and post - minutes - slip.at > base.STALE_MINUTES else found["state"]
    return out | {"状態": state, "実際のオッズ": found["odds"], "上限": found["odds_high"]}


def attach(ledger: pd.DataFrame, shelf: RecordShelf, cards: RaceCards) -> pd.DataFrame:
    """台帳の全部の買い目に、実際のオッズの列を足した表。"""
    rows = []
    for race_id, part in ledger.groupby("race_id", sort=False):
        post = cards.races(race_id[:8]).get(race_id)
        boards = shelf.seen(race_id, post, sorted(set(part["分前"]))) if post is not None else {}
        rows += [(at, look(boards.get(row.分前), row.券種, [row.a, row.b, row.c], post or 0, row.分前)) for at, row in zip(part.index, part.itertuples(index=False))]
    found = pd.DataFrame([row for _, row in rows], index=[at for at, _ in rows]).reindex(columns=ADDED)
    return ledger.join(found)


def keep_old(new: pd.DataFrame, path: Path) -> pd.DataFrame:
    """今回は記録が見つからなかった行に、前の回の値を残す。"""
    if not path.exists():
        return new
    old = pd.read_csv(path, dtype={"race_id": str}, encoding="utf-8-sig").drop_duplicates(KEY).set_index(KEY)
    was = new[KEY].merge(old[ADDED].reset_index(), on=KEY, how="left")
    lost = (new["状態"] == NONE).to_numpy() & was["状態"].notna().to_numpy() & (was["状態"] != NONE).to_numpy()
    out = new.copy()
    for name in ADDED:
        out[name] = np.where(lost, was[name], out[name])
    return out


def aligned(table: pd.DataFrame) -> pd.DataFrame:
    """オッズの表と突き合わせるための、組番の並びをそろえた列（行の順はそのまま）。"""
    combos = [combination(row.券種, [row.a, row.b, row.c]) for row in table.itertuples()]
    return pd.DataFrame(combos, columns=LEGS).assign(race_id=table["race_id"].to_numpy(), ticket=table["券種"].to_numpy(), minutes=table["分前"].to_numpy())


def with_estimate(table: pd.DataFrame, store: Path = STORE) -> pd.DataFrame:
    """買う時刻の見積もりを足す。c19 をまだ流していない日は空のまま。"""
    keys, wanted = ["race_id", "minutes", "ticket", *LEGS], aligned(table)
    files = [path for day in sorted(set(wanted["race_id"].str[:8])) if (path := store / f"{day}.parquet").exists()]
    parts = [pd.read_parquet(path, columns=[*keys, *GUESS], filters=[("race_id", "in", sorted(set(wanted["race_id"])))]) for path in files]
    if not parts:
        return table.assign(**{name: np.nan for name in GUESS.values()})
    met = wanted.merge(pd.concat(parts).astype({name: int for name in LEGS}).drop_duplicates(keys), on=keys, how="left")
    return table.assign(**{name: met[column].to_numpy() for column, name in GUESS.items()})


def with_final(table: pd.DataFrame, final: FinalOdds) -> pd.DataFrame:
    """確定オッズ（複勝とワイドは下限）を足す。まだ無ければ空のまま。"""
    keys, wanted = ["race_id", "ticket", *LEGS], aligned(table)
    saved = pd.concat([final.table(ticket, sorted(set(part["race_id"]))).assign(ticket=ticket) for ticket, part in wanted.groupby("ticket")])
    met = wanted.merge(saved.astype({name: int for name in LEGS} | {"odds": float}).drop_duplicates(keys), on=keys, how="left")
    return table.assign(**{FINAL: met["odds"].to_numpy()})


def summary(table: pd.DataFrame) -> pd.DataFrame:
    """方式・対象・買う時刻・券種ごとの数と、確定・見積もり・実際の3つの比のまん中。"""
    live, guess, final = (pd.to_numeric(table[name]) for name in ("実際のオッズ", GUESS["hat"], FINAL))
    keys = ["方式", "対象", "分前", "券種"]
    out = table.assign(点=1, オッズあり=table["状態"] == SOLD, 見実=guess / live, 確実=final / live, 確見=final / guess).groupby(keys, sort=False).agg(
        レース=("race_id", "nunique"), 点=("点", "sum"), オッズあり=("オッズあり", "sum"), 発表のまん中=("発表（発走の何分前）", "median"), 見実=("見実", "median"), 確実=("確実", "median"), 確見=("確見", "median"))
    return out.rename(columns={"発表のまん中": "発表のまん中（分前）", "見実": "見積もり÷実際", "確実": "確定÷実際", "確見": "確定÷見積もり"}).reset_index()


def main() -> None:
    common.lower_priority()
    words = [Path(word) for word in sys.argv[1:]]
    path, folder = words[0] if words else LEDGER, words[1] if len(words) > 1 else pool_paths.REPORT
    if not path.exists():
        print(f"台帳がまだありません（{path}）。何も書かずに終わります。")
        return
    ledger, shelf = read_ledger(path), RecordShelf()
    if ledger.empty:
        print("台帳に買い目の行がまだありません。何も書かずに終わります。")
        return
    out = folder / f"{NAME}.csv"
    table = with_final(with_estimate(keep_old(attach(ledger, shelf, RaceCards(shelf)), out)), FinalOdds(shelf))
    table.to_csv(out, index=False, encoding="utf-8-sig")
    states = table["状態"].value_counts().to_dict()
    text = f"# 台帳の買い目の、買う時刻の実際のオッズ\n\n台帳の買い目 {len(table):,} 点・{table['race_id'].nunique()} レース（{table['開催日'].min()}〜{table['開催日'].max()}）。状態: {'・'.join(f'{name} {count}' for name, count in states.items())}。\n\n{summary(table).to_markdown(index=False, floatfmt='.3f')}\n"
    (folder / f"{NAME}.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
