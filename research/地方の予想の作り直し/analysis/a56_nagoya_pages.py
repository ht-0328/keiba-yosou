"""名古屋競馬の公式サイトの、すぐ消える資料を残す（競走成績表の PDF と、砂の補充・砂厚の調整の記録）。

    uv run python "research/地方の予想の作り直し/analysis/a56_nagoya_pages.py"

- 成績表の PDF（馬ごとの単勝の票数・通過順・事故・制裁）は、直近の1開催分しか載らない。毎日1回動かして、まだ無いものだけを取る。
- 公開されているページを1つずつ間を空けて読む。robots.txt で断られている場所（管理用のフォルダ）は読まない。残したものは Git に入れない・配らない。
- 使うのは将来の材料づくりだけ。最後の評価の期間に当たる日の中身は、集計に使わない（common.TEST_FROM の決まりのまま）。
出力は reports/地方の予想の作り直し/外部の情報/名古屋/（成績表の PDF・一覧.csv・砂の記録）。
"""

from __future__ import annotations

import csv
import hashlib
import html
import re
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402

SITE = "https://www.nagoyakeiba.com"
REPORTS_PAGE, SAND_PAGE = f"{SITE}/info/race/racereport/", f"{SITE}/info/race/dirt_course/"
FOLDER = common.REPORTS / "外部の情報" / "名古屋"
PAUSE = 5.0
LINK = re.compile(r'<a[^>]+href="((?:https://www\.nagoyakeiba\.com)?/info/race/file/([0-9a-f]+)\.pdf)"[^>]*>(.*?)</a>', re.S)


def read(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (personal research; low rate)"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def links(page: str) -> list[tuple[str, str, str]]:
    """一覧のページから、競走成績表の（URL・番号・題）を読む。"""
    out = {}
    for url, number, title in LINK.findall(page):
        name = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]*>", " ", title))).strip()
        if "成績表" in name:
            out[number] = (url if url.startswith("http") else SITE + url, number, name)
    return list(out.values())


def save_reports() -> int:
    """まだ無い成績表だけを残す。残した数を返す。"""
    FOLDER.mkdir(parents=True, exist_ok=True)
    count = 0
    for url, number, name in links(read(REPORTS_PAGE).decode("utf-8", "replace")):
        path = FOLDER / f"{number}.pdf"
        if path.exists():
            continue
        time.sleep(PAUSE)
        body = read(url)
        if not body.startswith(b"%PDF"):
            continue
        path.write_bytes(body)
        with (FOLDER / "一覧.csv").open("a", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow([f"{datetime.now():%Y-%m-%d %H:%M}", number, name, len(body)])
        count += 1
    return count


def save_sand() -> bool:
    """砂の記録のページを、中身が変わったときだけ残す。"""
    body = read(SAND_PAGE)
    text = re.sub(r"\s+", " ", re.sub(rb"<(script|style).*?</\1>", b" ", body, flags=re.S).decode("utf-8", "replace"))
    path = FOLDER / f"砂の記録-{hashlib.sha256(text.encode('utf-8')).hexdigest()[:12]}.html"
    if path.exists():
        return False
    path.write_bytes(body)
    return True


if __name__ == "__main__":
    saved = save_reports()
    time.sleep(PAUSE)
    print(f"{datetime.now():%Y-%m-%d %H:%M} 成績表 {saved} 件・砂の記録 {'変わった' if save_sand() else '同じ'}", flush=True)
