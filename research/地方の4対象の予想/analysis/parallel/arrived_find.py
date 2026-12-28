"""4対象のレースごとに、買う時刻（発走 10 分前・8 分前）までに届いていた発表を調べて、付表（並行記録/届いた発表.csv）に足す。

- 付表は足すだけで、書いた行は変えない（オッズの記録の元ファイルは、あとで上書きされることがある。調べた日の答えを残す）。発走の前のレースは、まだ調べない。
- 台帳にまだ無いレース（届いた分の版が、これから判断するレース）は、届いていた発表の断面を 作業/届いた分.parquet に書く。arrived_decide.py がこれを読む。
- 断面の中身は、時系列の元ファイル（あとから全部の発表分を取ったもの）の、同じ発表の分。その発表が時系列に無いときは、それより前でいちばん新しい発表を使う。
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd

import places
import arrived
import base
import common
import ledger
import p10_ledger
import raw_odds
from pool_shelf import ALL_TICKETS, HISTORY, RecordShelf

TABLE_COLUMNS = ["race_id", "target", "date", "buy", "model", "known", "reason", "at", "minutes_before", "raw"]
SPEC = "0B41"
NOT_FOUND = f"{arrived.LOST}（通知の記録にも、オッズの記録にも、買う時刻までに取った発表が無い）"
NO_SOURCE = f"{arrived.LOST}（届いていた発表の断面が、手元の時系列に無い）"


def post_minute(text: str) -> int:
    return int(text[:2]) * 60 + int(text[2:])


def clock(minute: int) -> str:
    """0 時からの分を、時刻の形にする（前の日の分は「前日」を付ける）。"""
    return ("前日 " if minute < 0 else "") + f"{minute % arrived.DAY // 60:02d}:{minute % 60:02d}"


def started(races: pd.DataFrame, now: datetime) -> pd.DataFrame:
    """発走の時刻を過ぎたレースだけ（これからのレースを「分からない」と書いてしまわないため）。"""
    post = pd.to_datetime(races["date"]) + pd.to_timedelta(races["post_time"].map(post_minute), unit="m")
    return races[post <= now]


def series(race_id: str) -> list[bytes]:
    """そのレースの時系列（単勝・複勝・枠連）の断面。元ファイルが無ければ空。"""
    key = race_id[:10] + race_id[14:16]
    path = raw_odds.CACHE / key[:4] / f"{SPEC}{key}.rtd"
    return raw_odds.records(path) if path.exists() else []


def sheet_row(race, buy: int, found: arrived.Arrival, usual: float, now: datetime) -> tuple:
    """付表の1行。``usual`` は、決めた方式の断面が発走の何分前の発表か（無ければ NaN）。"""
    post, usual = post_minute(race.post_time), "" if pd.isna(usual) else int(usual)
    head, tail = (race.date, race.target, race.race_id, buy, found.source), (f"{found.taken:%H:%M:%S}" if found.taken else "", usual)
    if found.at is None:
        return (*head, "", "", "", "", *tail, "", f"{now:%Y-%m-%d %H:%M:%S}")
    same = "" if usual == "" else ("同じ" if post - found.at == usual else "違う")
    return (*head, found.at, clock(found.at), post - found.at, post - buy - found.at, *tail, same, f"{now:%Y-%m-%d %H:%M:%S}")


def look(races: pd.DataFrame, known: set[tuple[str, int]], usual: pd.Series, shelf: RecordShelf, now: datetime) -> list[tuple]:
    """まだ付表に無い（レース, 買う時刻）を調べた行。``usual`` は（race_id, K14 か K12）→ 決めた方式の断面が発走の何分前の発表か。"""
    rows = []
    for race in races.itertuples():
        buys = [buy for buy in arrived.MODEL_OF if (race.race_id, buy) not in known]
        if not buys:
            continue
        slips, post = shelf.slips(race.race_id, (ALL_TICKETS, *HISTORY)), post_minute(race.post_time)
        for buy in buys:
            before = usual.get((race.race_id, f"K{arrived.MODEL_OF[buy]}"), float("nan"))
            rows.append(sheet_row(race, buy, arrived.find(race.race_id, race.date, post, buy, slips), before, now))
    return rows


def fresh(sheet: pd.DataFrame, book: pd.DataFrame, waiting: set[str], end: str) -> pd.DataFrame:
    """届いた分の版が、これから判断するレース（付表にあり、結果待ちの日でなく、台帳にまだ無い）。"""
    mine = book[book["方式"] == arrived.METHOD]
    done = set(zip(mine["race_id"], mine["分前"].astype(int)))
    inside = sheet[(sheet["開催日"] >= places.START) & (sheet["開催日"] < end) & ~sheet["開催日"].isin(waiting)]
    return inside[[pair not in done for pair in zip(inside["race_id"], inside["分前"].astype(int))]]


def snapshot_row(row: dict, records: list[bytes]) -> tuple:
    """判断に使う表の1行（TABLE_COLUMNS）。``records`` は、そのレースの時系列の断面。``minutes_before`` は、使う断面が発走の何分前の発表か。"""
    buy, at = int(row["分前"]), row["発表（0時からの分）"]
    head = (row["race_id"], row["対象"], row["開催日"], buy, arrived.MODEL_OF[buy])
    if pd.isna(at):
        return (*head, False, NOT_FOUND, None, None, None)
    held = arrived.record_at(records, int(at))
    if held is None:
        return (*head, False, NO_SOURCE, None, None, None)
    post = int(at) + int(row["発走の何分前の発表か"])
    return (*head, True, "", held[1], post - held[1], held[0])


def snapshot_rows(todo: pd.DataFrame) -> pd.DataFrame:
    rows = [snapshot_row(row, series(row["race_id"])) for row in todo.to_dict("records")]
    return pd.DataFrame(rows, columns=TABLE_COLUMNS).astype({"known": bool})


def main() -> None:
    end = places.must_be_parallel()
    common.lower_priority()
    arrived.TABLE.unlink(missing_ok=True)          # 途中で止まったときに、前の回の表で判断を作らせない
    now = datetime.now()
    races = pd.read_parquet(base.DATA / "races.parquet")
    races = races[(races["target"] != base.OTHER) & (races["date"] >= places.START) & (races["date"] < end) & races["post_time"].fillna("").str.fullmatch(r"\d{4}")]
    usual = pd.read_parquet(base.DATA / f"raw-{SPEC}-最後.parquet", columns=["race_id", "which", "minutes_before"]).set_index(["race_id", "which"])["minutes_before"]
    sheet = arrived.read_sheet()
    found = look(started(races, now), set(zip(sheet["race_id"], sheet["分前"].astype(int))), usual, RecordShelf(), now)
    ledger.append(arrived.SHEET, arrived.SHEET_COLUMNS, found)
    book = ledger.Ledger(places.OUT, "", now).read()
    todo = snapshot_rows(fresh(arrived.read_sheet(), book, set(p10_ledger.read_json(places.PENDING, [])), end))
    todo.to_parquet(arrived.TABLE, index=False)
    kinds = pd.DataFrame(found, columns=arrived.SHEET_COLUMNS)["出どころ"].value_counts().to_dict() if found else {}
    print(f"届いた発表: 調べた {len(found)} 件 {kinds}・これから判断する {len(todo)} 件（うち分からない {int((~todo['known']).sum())} 件）", flush=True)


if __name__ == "__main__":
    main()
