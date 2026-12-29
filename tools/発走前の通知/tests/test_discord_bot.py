"""DiscordBot（スレッドを作る・参加させる）のテスト。Discord には送らず、つなぎ（opener）を差し替える。"""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request
from email.message import Message

import pytest

from 発走前の通知.discord_bot import DiscordBot

API = "https://example.invalid/api"


class _Response:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self) -> bytes:
        return self._body


class _Opener:
    """送られた Request を覚えて、決めた返事を返す。``failure`` があれば、それを起こす。"""

    def __init__(self, body: bytes = b"", failure: urllib.error.HTTPError | None = None) -> None:
        self.requests: list[urllib.request.Request] = []
        self._body = body
        self._failure = failure

    def __call__(self, request: urllib.request.Request, timeout: int) -> _Response:
        self.requests.append(request)
        if self._failure:
            raise self._failure
        return _Response(self._body)


def test_スレッドを作る_親の投稿の無い公開スレッド() -> None:
    opener = _Opener(b'{"id": "777"}')
    assert DiscordBot("合言葉", opener=opener, api=API).start_thread("555", "12/29（火）地方競馬") == "777"
    (request,) = opener.requests
    assert (request.get_method(), request.full_url) == ("POST", f"{API}/channels/555/threads")
    assert request.get_header("Authorization") == "Bot 合言葉"
    assert json.loads(request.data.decode("utf-8")) == {"name": "12/29（火）地方競馬", "type": 11, "auto_archive_duration": 1440}


def test_スレッドに参加させる_返事の中身が無くてもよい() -> None:
    opener = _Opener(b"")
    DiscordBot("合言葉", opener=opener, api=API).add_member("777", "999")
    (request,) = opener.requests
    assert (request.get_method(), request.full_url, request.data) == ("PUT", f"{API}/channels/777/thread-members/999", None)


def test_サーバーの持ち主を読む() -> None:
    opener = _Opener(b'{"id": "1", "owner_id": "999"}')
    assert DiscordBot("合言葉", opener=opener, api=API).owner_of("1") == "999"
    assert opener.requests[0].get_method() == "GET"


def test_失敗は_合言葉を出さずに_RuntimeError() -> None:
    failure = urllib.error.HTTPError(API, 403, "error", Message(), io.BytesIO(b'{"message": "Missing Permissions"}'))
    with pytest.raises(RuntimeError, match="HTTP 403") as caught:
        DiscordBot("合言葉", opener=_Opener(failure=failure), api=API).start_thread("555", "名前")
    assert "合言葉" not in str(caught.value)
