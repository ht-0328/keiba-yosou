"""4対象の判断（作業/判断/）を台帳に足す。書いてある行は変えない（ledger.py）。

- 結果待ちの日（p03 が書く）のレースは、今回は足さない。結果が入ったあとの回で足す。
- 決めた方式（届いた分の版も）と今の方式は、記録の初日から足す。候補の届いた分の版は、元の候補と同じ日から足す。あとから加わった候補は、初めて台帳に足す回に、決めた方式がまだ記録していなかった最初の日から足す
  （結果を見たあとのレースへ、さかのぼった記録を作らない）。その日は 並行記録/方式の初日.json に残し、あとで変えない。
"""

from __future__ import annotations

import json
import subprocess
from datetime import date, datetime, timedelta

import pandas as pd

import places
import arrived
import live_notice
import record_files
from ledger import Ledger

FIRST_DAYS = places.OUT / "方式の初日.json"


def version() -> str:
    """計算したコードの版。まだコミットしていない変更があれば + を付ける。"""
    def git(*words: str) -> str:
        return subprocess.run(["git", *words], cwd=places.HERE, capture_output=True, text=True, encoding="utf-8", stdin=subprocess.DEVNULL, check=True).stdout.strip()

    return git("rev-parse", "--short", "HEAD") + ("+" if git("status", "--porcelain", "--untracked-files=no", "--", "..") else "")


def first_day(method: str, target: str, before: pd.DataFrame, saved: dict[str, str]) -> str:
    """その方式を記録し始める開催日。``before`` は今回の分を足す前の台帳、``saved`` は前に決めた初日（決めたら足す）。"""
    if method in (places.MAIN_METHOD, places.CURRENT_METHOD, arrived.METHOD):
        return places.START
    if method == live_notice.NAME:
        return live_notice.START
    if method.endswith(arrived.SUFFIX):
        return first_day(method.removesuffix(arrived.SUFFIX), target, before, saved)
    key = f"{method}|{target}"
    if key not in saved:
        done = before.loc[(before["方式"] == places.MAIN_METHOD) & (before["対象"] == target), "開催日"]
        saved[key] = (date.fromisoformat(done.max()) + timedelta(days=1)).isoformat() if len(done) else places.START
    return saved[key]


def read_json(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def main() -> None:
    places.must_be_parallel()
    book = Ledger(places.OUT, version(), datetime.now())
    before, waiting, saved = book.read(), set(read_json(places.PENDING, [])), read_json(FIRST_DAYS, {})
    for method, target, minutes, records in record_files.read_all():
        ready = [one for one in records if one.date not in waiting]
        added, gaps = book.add(method, target, minutes, ready, first_day(method, target, before, saved))
        print(f"{method}・{target}・K{minutes}: 足した {added} レース・食い違い {gaps} レース・結果待ち {len(records) - len(ready)} レース", flush=True)
    FIRST_DAYS.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
