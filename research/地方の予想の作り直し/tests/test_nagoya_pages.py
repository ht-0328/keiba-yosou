"""名古屋の成績表の一覧の読み取り（a56）を、架空のページで確かめる。"""

from __future__ import annotations

from 地方の予想の作り直し.analysis import a56_nagoya_pages as pages

PAGE = """<a href="https://www.nagoyakeiba.com/info/schedule/file/aa11.pdf">開催日程</a>
<li><a target="_blank" href="https://www.nagoyakeiba.com/info/race/file/bb22.pdf"><span>第1回 名古屋競馬 第1日競走成績表</span></a></li>
<li><a href="/info/race/file/cc33.pdf">第1回 名古屋競馬  第2日競走成績表</a></li>
<li><a href="/info/race/file/cc33.pdf">第1回 名古屋競馬  第2日競走成績表</a></li>
<a href="/info/race/file/dd44.pdf">お知らせ</a>"""


def test_成績表のリンクだけを_1回ずつ読む():
    assert pages.links(PAGE) == [("https://www.nagoyakeiba.com/info/race/file/bb22.pdf", "bb22", "第1回 名古屋競馬 第1日競走成績表"),
                                 ("https://www.nagoyakeiba.com/info/race/file/cc33.pdf", "cc33", "第1回 名古屋競馬 第2日競走成績表")]
