"""高知のページの収集（a46）が、サイトに断られたら止まり、二度と読みに行かないことを確かめる（通信はしない）。"""

from __future__ import annotations

import io
import urllib.error
import urllib.request

import pytest

from 地方の予想の作り直し.analysis import a46_kochi_pages as pages


def test_よその場所へ飛ばされたら_断られたとする():
    request = urllib.request.Request(pages.SITE)
    with pytest.raises(pages.Refused):
        pages.StayOnSite().redirect_request(request, None, 302, "Found", {}, "http://127.0.0.1")
    assert pages.StayOnSite().redirect_request(request, None, 302, "Found", {}, f"{pages.SITE}?p=1") is not None


@pytest.mark.parametrize("code", pages.REFUSED)
def test_断りの番号は_断られたとする(monkeypatch, code):
    def refuse(*_, **__):
        raise urllib.error.HTTPError(pages.SITE, code, "", {}, io.BytesIO())

    monkeypatch.setattr(pages.OPENER, "open", refuse)
    with pytest.raises(pages.Refused):
        pages.read(pages.SITE)


def test_断られたら印を残し_次からは読まない(monkeypatch, tmp_path):
    calls = []

    def refuse(url):
        calls.append(url)
        raise pages.Refused("よそへ")

    monkeypatch.setattr(pages, "STOP", tmp_path / "高知" / "止める.txt")
    monkeypatch.setattr(pages, "read", refuse)
    pages.main("sand")
    pages.main("sand")
    assert len(calls) == 1
    assert pages.STOP.exists()
