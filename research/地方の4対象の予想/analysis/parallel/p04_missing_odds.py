"""発走前のオッズ（0B41）の元ファイルが無いか、買う時刻まで届いていないレースの一覧を書く。取得そのものは nvdata-store の fetch-history がする。

    p04_missing_odds.py            # 一覧を書く。取り足すレースがあれば、取得のコマンドを出して止まる
    p04_missing_odds.py --fetch    # 一覧のレースを、その場で fetch-history に取らせる（毎晩の自動の起動で使う）
    p04_missing_odds.py --go       # 取れなかった分を残して進む（--fetch と一緒に付けると、取ってから、残りがあっても進む）

- 一覧: 作業/0B41の一覧.txt（1行に「0B41,要求キー」）。空なら、そのまま次へ進む。
- 当日に通知が取ったファイルは、発走の 10 分ほど前で切れている。確定の断面が入っていなければ、取り直す（最後の買う時刻の断面が抜けないように）。
- 取りに行くのは、発走から SETTLE_MINUTES 分たったレースだけ。発走の前に取ると、まだ発売が始まっていないだけのレースが「なし」と記録されたり、
  途中までのファイルになったりする（昼間に流しても、その日のこれからのレースには触れない）。
- 提供元に無かったレース（取得の記録が「なし」）は、一覧に入れない。判断は「オッズなし」の扱い（見送りか、代替の買い目）になる。
  ただし、発走から SETTLE_MINUTES 分たつ前に取った「なし」は数えない（もう一度取りに行く）。
- 一度に取るのは MOST レースまで。それより多いときは、取らずに止まる（大量の取得は、先に相談する）。
"""

from __future__ import annotations

import csv
import os
import subprocess
import sys
from collections.abc import Mapping
from datetime import datetime, timedelta
from pathlib import Path

import places
import base
import common
import pandas as pd
import raw_odds

LIST, DONE = places.WORK / "0B41の一覧.txt", places.WORK / "0B41の取得の記録.csv"
SPEC, NOTHING = "0B41", "なし"
#: 過去のオッズを取る道具（nvstore fetch-history）のある置き場の候補（前から順に探す）。
STORES = (base.PROJECT.parent / "nvdata-store-worktree-odds-recorder", base.PROJECT.parent / "nvdata-store")
NOTIFY_LOGS = base.PROJECT.parent / "keiba-yosou" / "reports" / "発走前の通知" / "logs"
MOST, FETCH_MINUTES = 600, 40
#: 発走からこの分数がたつまでは、取りに行かない（確定の断面が入るのを待つ）。発走時刻の読めないレースは、開催日の次の日になってから。
SETTLE_MINUTES, UNKNOWN_POST = 30, 24 * 60


def whole(path: Path) -> bool:
    """確定の断面まで入っているか。"""
    return path.exists() and any(chr(record[2]) != raw_odds.MIDDLE for record in raw_odds.records(path))


def settle_times(races: pd.DataFrame, first: str, end: str) -> dict[str, datetime]:
    """対象のレース（中止を除く）の要求キー → 取りに行ってよい時刻（発走から SETTLE_MINUTES 分あと）。"""
    part = races[(races["target"] != base.OTHER) & (races["date"] >= first) & (races["date"] < end) & (races["stage"] != "9")]
    text = part["post_time"].fillna("").astype(str) if "post_time" in part else pd.Series("", index=part.index)
    known = text.str.fullmatch(r"\d{4}")
    minutes = (text.str[:2].where(known, "0").astype(int) * 60 + text.str[2:].where(known, "0").astype(int)).where(known, UNKNOWN_POST)
    times = pd.to_datetime(part["date"]) + pd.to_timedelta(minutes + SETTLE_MINUTES, unit="m")
    keys = part["race_id"].str[:10] + part["race_id"].str[14:16]
    return {key: at.to_pydatetime() for key, at in sorted(zip(keys, times))}


def keys_of(races: pd.DataFrame, first: str, end: str, now: datetime | None = None) -> list[str]:
    """対象のレースの要求キー。``now`` を渡すと、取りに行ってよい時刻を過ぎたレースだけ。"""
    return [key for key, at in settle_times(races, first, end).items() if now is None or at <= now]


def taken_at(row: list[str]) -> datetime | None:
    """取得の記録の1行の、取った時刻（読めなければ None）。"""
    try:
        return datetime.fromisoformat(row[4])
    except (IndexError, ValueError):
        return None


def absent(done: Path = DONE, times: Mapping[str, datetime] | None = None) -> set[str]:
    """提供元に無いと分かったキー。``times``（要求キー → 取りに行ってよい時刻）を渡すと、その時刻より前に取った「なし」は数えない。"""
    if not done.exists():
        return set()
    with done.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.reader(handle) if len(row) > 3 and row[0] == SPEC and row[3] == NOTHING]
    if times is None:
        return {row[1] for row in rows}
    return {row[1] for row in rows if row[1] not in times or ((taken := taken_at(row)) is not None and taken >= times[row[1]])}


def missing(keys: list[str], cache: Path = raw_odds.CACHE, gone: set[str] = frozenset()) -> list[str]:
    return [key for key in keys if key not in gone and not whole(cache / key[:4] / f"{SPEC}{key}.rtd")]


def store(folders: tuple[Path, ...] = STORES) -> Path:
    found = [folder for folder in folders if (folder / "src" / "nvstore" / "recorder" / "history_fetcher.py").exists()]
    if not found:
        raise SystemExit("過去のオッズを取る道具（nvstore fetch-history）が見つかりません")
    return found[0]


def words(until: str = "") -> list[str]:
    """fetch-history を起動する引数（プログラムから後ろ）。"""
    return ["-m", "nvstore.cli", "fetch-history", "--keys", str(LIST), "--done", str(DONE), "--yield-to", str(NOTIFY_LOGS), *(["--until", until] if until else [])]


def command() -> str:
    return f'cd "{store().as_posix()}" && PYTHONUTF8=1 .venv/Scripts/python.exe ' + " ".join(f'"{Path(word).as_posix()}"' if ":" in word else word for word in words()) + " < /dev/null"


def forget(keys: list[str], done: Path = DONE) -> None:
    """取り直すキーを、取得の記録から消す（記録に残っていると、取得の道具が飛ばす）。"""
    if not done.exists():
        return
    with done.open(newline="", encoding="utf-8") as handle:
        kept = [row for row in csv.reader(handle) if row and row[1] not in set(keys)]
    with done.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows(kept)


def fetch() -> None:
    """一覧のレースを fetch-history に取らせる。通知が NV-Link を使わない間だけ進み、FETCH_MINUTES 分で打ち切る。"""
    folder, until = store(), f"{datetime.now() + timedelta(minutes=FETCH_MINUTES):%H:%M}"
    subprocess.run([str(folder / ".venv" / "Scripts" / "python.exe"), *words(until)], cwd=folder, env=os.environ | {"PYTHONUTF8": "1"}, stdin=subprocess.DEVNULL, check=False)


def listed(end: str, now: datetime | None = None) -> list[str]:
    """足りないレースの一覧を書いて、返す。発走から SETTLE_MINUTES 分たっていないレースは、一覧に入れない。"""
    races = pd.read_parquet(base.DATA / "races.parquet")
    left = missing(keys_of(races, places.START, end, now or datetime.now()), gone=absent(times=settle_times(races, places.START, end)))
    LIST.write_text("".join(f"{SPEC},{key}\n" for key in left), encoding="utf-8", newline="\n")
    return left


def main() -> None:
    end = places.must_be_parallel()
    common.lower_priority()
    left = listed(end)
    print(f"発走前のオッズを取り足すレース: {len(left)}", flush=True)
    if len(left) > MOST:
        raise SystemExit(f"取り足すレースが {MOST} を超えています。大量の取得になるので、取る前に相談してください（一覧: {LIST}）")
    if left:
        forget(left)
    if left and "--fetch" in sys.argv:
        fetch()
        left = listed(end)
        print(f"取ったあとに残ったレース: {len(left)}", flush=True)
    if left and "--go" not in sys.argv:
        raise SystemExit("次を流してオッズを取ってから、もう一度 run.py を流してください（通知が NV-Link を使わない間だけ取る）:\n" + command())


if __name__ == "__main__":
    main()
