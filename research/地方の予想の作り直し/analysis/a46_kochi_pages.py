"""高知けいばの公式サイトが公開している、レース後の騎手コメントと、開催日ごとの砂の厚さを集める。

    uv run python "research/地方の予想の作り直し/analysis/a46_kochi_pages.py" comments   # 全レース・全馬のコメント（2024-03-11〜）
    uv run python "research/地方の予想の作り直し/analysis/a46_kochi_pages.py" sand       # 内から1mごとの砂の厚さ（2014-12〜）

- 公開されているページを、1ページずつ間を空けて読む（PAUSE 秒）。robots.txt は空で、自動取得を断る記載は見当たらない（2026-12-28 に確認）。
- サイトに断られたら（よその場所へ飛ばされる・401・403・429）、その場で止めて印（STOP）を残す。印があるあいだは1ページも読まない。
  2026-12-28 に、無いページが続いたところで断られた。印を消して再開するのは、サイトに確かめてからにする。
- 残すのは本文の部分だけ（reports の中。Git には入れない・配らない）。やり直すと、まだ無いページから続ける。続けて失敗したら止める。
- 最後の評価の期間（common.TEST_FROM 以降）のレースのページは集めない。
出力は reports/地方の予想の作り直し/外部の情報/高知/<種類>/<番号>.html.gz。
"""

from __future__ import annotations

import gzip
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402

SITE = "https://www.keiba.or.jp/"
FOLDER = common.REPORTS / "外部の情報" / "高知"
PAUSE = 4.0
GIVE_UP = 8
STOP = FOLDER / "断られたので読まない.txt"
REFUSED = (401, 403, 429)
KOCHI = "54"
FIRST_COMMENT = "2024-03-11"
BODY = re.compile(r'<div id="the-content" class="entry-content">(.*?)<footer', re.S)
SAND_LINK = re.compile(r'<h2><a href="https?://www\.keiba\.or\.jp/\?p=(\d+)"[^>]*title="(?:(\d{4})年)?(\d+)月(\d+)日の馬場状態')


class Refused(Exception):
    """サイトが読み取りを断った。"""


class StayOnSite(urllib.request.HTTPRedirectHandler):
    """よその場所へ飛ばされたら、ついて行かずに「断られた」とする。"""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urllib.parse.urlsplit(newurl).hostname != urllib.parse.urlsplit(SITE).hostname:
            raise Refused(f"{newurl} へ飛ばされた")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


OPENER = urllib.request.build_opener(StayOnSite)


def read(url: str) -> str | None:
    """1ページ読む。無いページ（404）は空、つながらないときは None。断られたら Refused。"""
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (personal research; low rate)"})
    try:
        with OPENER.open(request, timeout=30) as response:
            return response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as error:
        if error.code in REFUSED:
            raise Refused(f"{error.code}") from error
        return "" if error.code == 404 else None
    except OSError:
        return None


def collect(kind: str, pages: dict[str, str]) -> None:
    """``pages``（番号 → URL）を順に読んで、本文だけを残す。"""
    folder = FOLDER / kind
    folder.mkdir(parents=True, exist_ok=True)
    left = [name for name in pages if not (folder / f"{name}.html.gz").exists()]
    print(f"{kind}: 残り {len(left):,} ページ（全 {len(pages):,}）", flush=True)
    failed, started = 0, time.time()
    for number, name in enumerate(left, 1):
        text = read(pages[name])
        if text is None:
            failed += 1
            if failed >= GIVE_UP:
                print(f"{failed} 回続けて読めなかったので止めます（{name}）", flush=True)
                return
            time.sleep(30)
            continue
        failed = 0
        found = BODY.search(text)
        (folder / f"{name}.html.gz").write_bytes(gzip.compress((found[1] if found else "").encode("utf-8")))
        if number % 100 == 0:
            print(f"{number:,}/{len(left):,} {name}（{time.time() - started:.0f} 秒）", flush=True)
        time.sleep(PAUSE)
    print(f"{kind}: 終わり", flush=True)


def comment_pages() -> dict[str, str]:
    races = pd.read_parquet(common.DATA / "races.parquet", columns=["race_id"])["race_id"].drop_duplicates()
    races = races[(races.str[8:10] == KOCHI) & (races.str[:8] >= FIRST_COMMENT.replace("-", "")) & (races.str[:8] < common.TEST_FROM.replace("-", ""))]
    names = sorted(races.str[:8] + races.str[14:16], reverse=True)          # 新しい順（途中でも、続いた期間として使える）
    return {name: f"{SITE}?postracecomment={name}" for name in names}


def sand_pages() -> dict[str, str]:
    """砂の厚さの記事の一覧（一覧のページをたどって集める）。"""
    pages, number = {}, 1
    while True:
        text = read(f"{SITE}?cat=36&paged={number}")
        found = SAND_LINK.findall(text or "")
        if not found:
            return pages
        for post, year, month, day in found:
            date = f"{year or '0000'}-{int(month):02d}-{int(day):02d}"          # 古い記事は題に年が無い（本文か記事の日付で後から決める）
            if date < common.TEST_FROM:
                pages[f"{date}-{post}"] = f"{SITE}?p={post}"
        number += 1
        time.sleep(PAUSE)


def main(kind: str) -> None:
    if STOP.exists():
        print(f"サイトに断られているので読まない（{STOP.name}）", flush=True)
        return
    try:
        collect(kind, comment_pages() if kind == "comments" else sand_pages())
    except Refused as reason:
        STOP.parent.mkdir(parents=True, exist_ok=True)
        STOP.write_text(f"{time.strftime('%Y-%m-%d %H:%M')} {kind}: {reason}\n", encoding="utf-8", newline="\n")
        print(f"断られたので止めます（{reason}）", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
