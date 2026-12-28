"""提供元（NV-Link）から、何をどこまで遡って取れるかを、少数のキーで試す（夜、通知が終わってから）。

    <nvdata-store の venv の python> a45_probe_provider.py keys   # 試すキーの一覧を作る（この研究の venv で）
    <nvdata-store の venv の python> a45_probe_provider.py run <通知の記録のフォルダ>

- 見るのは「返ってきたか・何件か・データ区分・発表時刻」だけ。着順や払戻の中身は読まない・残さない。
- 時系列（0B41・0B42）は 2005〜2024 年の数レース、全券種のオッズ（0B30）・票数（0B20）・馬体重・馬場・取消は 1〜60 日前を試す。
- 間を空けて1件ずつ取る。通知がふさがっている間は待つ。
出力は reports/地方の予想の作り直し/調査/取得できる範囲の試し.csv。
"""

from __future__ import annotations

import csv
import sys
import time
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[3] / "reports" / "地方の予想の作り直し"
KEYS = FOLDER / "data" / "probe-keys.csv"
OUT = FOLDER / "調査" / "取得できる範囲の試し.csv"
MONTHS = ("2016-06", "2018-06", "2019-12", "2020-01", "2020-06", "2021-06", "2022-01", "2022-06", "2023-01", "2023-06", "2023-10", "2023-12", "2024-01", "2024-06", "2025-06", "2026-03")
DAYS_AGO = (0, 1, 2, 3, 6, 7, 8, 14, 30, 60)


def make_keys() -> None:
    import pandas as pd

    ids = pd.read_parquet(FOLDER / "data" / "features.parquet", columns=["race_id"])["race_id"].drop_duplicates()
    rows = []
    for month in MONTHS:
        some = ids[ids.str[:6] == month.replace("-", "")].sort_values()
        if some.empty:
            continue
        race = some.iloc[len(some) // 2]
        for spec in ("0B41", "0B42"):
            rows.append((spec, race[:10] + race[14:16], "時系列"))
    races = pd.read_parquet(FOLDER / "data" / "races.parquet", columns=["race_id"])["race_id"].drop_duplicates()
    today = datetime.now().date()
    for ago in DAYS_AGO:
        day = (today - timedelta(days=ago)).strftime("%Y%m%d")
        rows += [(spec, day, f"{ago}日前") for spec in ("0B11", "0B14")]
        some = races[(races.str[:8] == day) & (races.str[8:10] != "83")].sort_values()
        if some.empty:
            continue
        race = some.iloc[len(some) // 2]
        for spec in ("0B30", "0B20", "0B34", "0B36"):
            rows += [(spec, race, f"{ago}日前・16桁"), (spec, race[:10] + race[14:16], f"{ago}日前・12桁")]
    with open(KEYS, "w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows(rows)
    print(f"{len(rows)} 件")


def ask(spec: str, key: str) -> list[str]:
    from nvstore.link32.nvlink_error import NVLinkError
    from nvstore.link_process import LinkProcess

    link, kinds, times, size, started = LinkProcess(), Counter(), [], 0, time.time()
    try:
        if not link.rt_open(spec, key):
            return ["なし", "0", "", "", "", f"{time.time() - started:.1f}"]
        for record in link.records():
            kinds[record[:3].decode("ascii", "replace")] += 1
            size += len(record)
            if record[:1] == b"O":
                times.append(record[27:35].decode("ascii", "replace"))
        return ["ok", str(sum(kinds.values())), "・".join(f"{name}×{count}" for name, count in sorted(kinds.items())), min(times, default=""), max(times, default=""), f"{time.time() - started:.1f}"]
    except NVLinkError as error:
        return [f"失敗 {error}"[:120], "", "", "", "", f"{time.time() - started:.1f}"]
    finally:
        link.close()


def run(logs: Path) -> None:
    from nvstore.recorder import LinkTurn, QuietWatcher

    watcher = QuietWatcher(logs)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(KEYS, newline="", encoding="utf-8") as source, open(OUT, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["種別", "キー", "試し", "結果", "件数", "中身（種別とデータ区分）", "最初の発表時刻", "最後の発表時刻", "秒"])
        for spec, key, label in csv.reader(source):
            while watcher.free_for(datetime.now()) <= timedelta(seconds=40):
                time.sleep(10)
            with LinkTurn():          # 発売中のオッズの記録と、同時に使わない
                row = [spec, key, label, *ask(spec, key)]
            writer.writerow(row)
            handle.flush()
            print(" ".join(row), flush=True)
            time.sleep(0.3)


if __name__ == "__main__":
    if sys.argv[1] == "keys":
        make_keys()
    else:
        run(Path(sys.argv[2]))
