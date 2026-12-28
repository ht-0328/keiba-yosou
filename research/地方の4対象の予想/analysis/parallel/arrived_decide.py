"""「届いた分」の版の判断を作る。arrived_find.py が書いた表（これから判断するレース）を、対象・買う時刻・月ごとに分けて、decide_<対象>.py を別のプロセスで流す。

- 決めた方式の段（decide_<対象>.py）を先に流しておく（能力の予想などの、当日のオッズを使わない材料は、その段が作ったものをそのまま使う）。
- どこかの組が失敗しても、ほかの組と、決めた方式の記録は止めない。失敗した組は 作業/届いた分の失敗.json に残し（成績の表に出る）、台帳に入らないので、次の回がやり直す。
"""

from __future__ import annotations

import json
import subprocess
import sys

import pandas as pd

import places
import arrived
import arrived_mode
import base
import record_files

STEPS = {base.GRADED: "decide_graded", base.KOCHI_FINAL: "decide_kochi", base.BANEI: "decide_banei", base.SOUTH: "decide_south"}


def groups(table: pd.DataFrame) -> list[tuple[str, int, str]]:
    """（対象, 買う時刻, 月）。月の古い順・対象の順・買う時刻の主なもの（10 分前）から。"""
    found = table.assign(month=table["date"].str[:7])[["target", "buy", "month"]].drop_duplicates()
    return sorted(((target, int(buy), month) for target, buy, month in found.itertuples(index=False, name=None)), key=lambda item: (item[2], base.TARGETS.index(item[0]), -item[1]))


def run(target: str, buy: int, month: str) -> int:
    """1つの組を別のプロセスで流して、終了コードを返す。"""
    command = [sys.executable, "-u", "-W", "ignore", str(places.HERE / f"{STEPS[target]}.py"), arrived_mode.FLAG, str(buy), arrived_mode.MONTH, month]
    return subprocess.run(command, stdin=subprocess.DEVNULL).returncode


def main() -> None:
    places.must_be_parallel()
    record_files.clear(only=f"*{arrived.SUFFIX}")
    table = pd.read_parquet(arrived.TABLE) if arrived.TABLE.exists() else pd.DataFrame(columns=["target", "buy", "date"])
    failed = []
    for target, buy, month in groups(table):
        print(f"-- {target}・{buy}分前・{month}", flush=True)
        code = run(target, buy, month)
        if code:
            record_files.clear(target, only=f"*{arrived.SUFFIX}", minutes=buy)
            failed.append(f"{target}・{buy}分前・{month}（終了コード {code}）")
            print(f"届いた分の版の失敗: {failed[-1]}", flush=True)
    arrived.FAILURES.write_text(json.dumps(failed, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    if table.empty:
        print("届いた分の版: 新しいレースなし", flush=True)


if __name__ == "__main__":
    main()
