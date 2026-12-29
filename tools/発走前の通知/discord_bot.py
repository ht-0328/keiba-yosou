"""Discord のボットで、通知のチャンネルにスレッドを作り、見る人をそのスレッドに参加させる。"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

#: Discord の API の入口。
API = "https://discord.com/api/v10"
#: 1回の問い合わせの待ち時間の上限（秒）。
_TIMEOUT = 30
#: Discord に名乗る User-Agent（無いと拒まれることがある）。
_USER_AGENT = "keiba-yosou-race-notify/1.0"
#: 作るスレッドの種類（公開スレッド）。
_PUBLIC_THREAD = 11
#: 投稿が無いままこの分数がたつと、スレッドが一覧から畳まれる（1日。畳まれても、投稿すれば開き直る）。
_ARCHIVE_MINUTES = 1440
#: スレッドの名前の長さの上限（Discord の決まり）。
_NAME_LIMIT = 100


class DiscordBot:
    """スレッドを作る所だけに使う（投稿はウェブフック ``DiscordWebhook``）。ウェブフックは、ふつうの文字のチャンネルにスレッドを作れないため。
    ボットには、そのチャンネルで「公開スレッドを作る」「メッセージを送る」権限が要る。失敗は ``RuntimeError``。
    """

    def __init__(self, token: str, *, opener: Callable[..., Any] = urllib.request.urlopen, api: str = API) -> None:
        self._token = token
        self._opener = opener
        self._api = api

    def start_thread(self, channel_id: str, name: str) -> str:
        """チャンネルに、親の投稿の無い公開スレッドを作って、その ID を返す（チャンネルには「スレッドを開始しました」の1行が出る）。"""
        body = {"name": name[:_NAME_LIMIT], "type": _PUBLIC_THREAD, "auto_archive_duration": _ARCHIVE_MINUTES}
        return str(self._call("POST", f"/channels/{channel_id}/threads", body)["id"])

    def add_member(self, thread_id: str, user_id: str) -> None:
        """その人をスレッドに参加させる（参加していないと、スレッドの中の投稿の知らせが届かない）。"""
        self._call("PUT", f"/channels/{thread_id}/thread-members/{user_id}")

    def owner_of(self, guild_id: str) -> str:
        """サーバーの持ち主の ID。"""
        return str(self._call("GET", f"/guilds/{guild_id}")["owner_id"])

    def _call(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        headers = {"Authorization": f"Bot {self._token}", "User-Agent": _USER_AGENT}
        data = None
        if body is not None:
            data, headers = json.dumps(body, ensure_ascii=False).encode("utf-8"), {**headers, "Content-Type": "application/json"}
        request = urllib.request.Request(f"{self._api}{path}", data=data, method=method, headers=headers)
        try:
            with self._opener(request, timeout=_TIMEOUT) as response:
                raw = response.read()
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:200]
            raise RuntimeError(f"Discord のボットの問い合わせに失敗しました（{method} {path}・HTTP {error.code}: {detail}）") from error
        return json.loads(raw) if raw else {}
