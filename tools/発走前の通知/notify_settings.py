"""通知の設定（Discord のウェブフック URL・発走の何分前か・自動購入の見張りの道具）。"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from 発走前の通知.folders import DEFAULT_FOLDER

#: 設定ファイルの名前（置き場所は reports/発走前の通知。Git 対象外）。
SETTINGS_FILE = "設定.json"
#: ウェブフック URL を入れる環境変数（設定ファイルより優先）。
WEBHOOK_ENV = "KEIBA_DISCORD_WEBHOOK"
#: ボットの合言葉を置くファイルの名前（設定ファイルと同じ置き場所。中身は合言葉だけ）。
BOT_TOKEN_FILE = "bot_token.txt"
#: ボットの合言葉を入れる環境変数（ファイルより優先）。
BOT_TOKEN_ENV = "KEIBA_DISCORD_BOT_TOKEN"
#: 発走の何分前に取り込みと予想を始めるか（既定）。10分前のオッズ ≒ 確定オッズ を前提にしているので前倒ししない。
DEFAULT_MINUTES_BEFORE = 10
#: WIN5 の取り込みと予想を、1レース目の発走の何分前に始めるか（既定）。WIN5 の予想は 3〜6 分かかるので、レースより前に始める。
DEFAULT_WIN5_MINUTES_BEFORE = 25
#: 自動購入の見張りを始めるプログラム（既定。``uv run --project <auto_buy_project>`` の後ろ。通知が ``--day <開催日>`` を付ける）。
DEFAULT_AUTO_BUY_PROGRAM: tuple[str, ...] = ("python", "auto_buy.py", "--buy")


@dataclass(frozen=True)
class NotifySettings:
    """ウェブフック URL と、発走の何分前に始めるか（WIN5 は1レース目の発走の何分前に始めるか）。

    設定ファイル ``reports/発走前の通知/設定.json``（``{"webhook_url": "https://discord.com/api/webhooks/…", "minutes_before": 10,
    "win5_minutes_before": 25}``。分の2つは省略できる）から読む。URL は環境変数 ``KEIBA_DISCORD_WEBHOOK`` があればそちら。
    無ければ空（投稿するときに ``require_webhook`` で止める）。

    ``auto_buy_project`` は、買い目の出たレースを自動で買う見張りの道具（このリポジトリの外）のフォルダ。設定ファイルに
    ``"auto_buy_project": "C:/…/自動投票"`` と書くと、中央の通知がその日の通知を始めるときに見張りを一緒に始める（``AutoBuyWatcher``）。
    書かなければ空で、自動では買わない。``auto_buy_program`` は始めるプログラム（省略すると ``python auto_buy.py --buy``）。

    ``bot_token`` は、その日の通知をスレッドにまとめるためのボットの合言葉（同じ置き場所の ``bot_token.txt`` か、環境変数
    ``KEIBA_DISCORD_BOT_TOKEN``）。あれば、通知は1日1つのスレッドを作ってその中に出す（``DayThreadPoster``）。無ければ、チャンネルにそのまま出す。
    設定ファイルに ``"day_thread": false`` と書くと、合言葉があってもスレッドにしない。``thread_member_ids`` は、スレッドに参加させる人の
    Discord の ID（``["123…"]``。省略するとサーバーの持ち主）。
    """

    webhook_url: str = ""
    minutes_before: int = DEFAULT_MINUTES_BEFORE
    win5_minutes_before: int = DEFAULT_WIN5_MINUTES_BEFORE
    auto_buy_project: str = ""
    auto_buy_program: tuple[str, ...] = DEFAULT_AUTO_BUY_PROGRAM
    bot_token: str = field(default="", repr=False)
    day_thread: bool = True
    thread_member_ids: tuple[str, ...] = ()

    @classmethod
    def load(cls, folder: Path = DEFAULT_FOLDER, environ: Mapping[str, str] | None = None) -> NotifySettings:
        environ = os.environ if environ is None else environ
        path = folder / SETTINGS_FILE
        data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        url = environ.get(WEBHOOK_ENV) or str(data.get("webhook_url") or "")
        return cls(url, int(data.get("minutes_before") or DEFAULT_MINUTES_BEFORE),
                   int(data.get("win5_minutes_before") or DEFAULT_WIN5_MINUTES_BEFORE),
                   str(data.get("auto_buy_project") or ""),
                   tuple(str(word) for word in data.get("auto_buy_program") or DEFAULT_AUTO_BUY_PROGRAM),
                   environ.get(BOT_TOKEN_ENV) or cls._bot_token(folder), data.get("day_thread") is not False,
                   tuple(str(member) for member in data.get("thread_member_ids") or ()))

    @staticmethod
    def _bot_token(folder: Path) -> str:
        path = folder / BOT_TOKEN_FILE
        return path.read_text(encoding="utf-8").strip() if path.is_file() else ""

    def require_webhook(self, folder: Path = DEFAULT_FOLDER) -> str:
        """ウェブフック URL。無ければ、どこに書けばよいかを添えて ``FileNotFoundError``。"""
        if self.webhook_url:
            return self.webhook_url
        raise FileNotFoundError(f"Discord のウェブフック URL がありません。{folder / SETTINGS_FILE} に"
                                f' {{"webhook_url": "https://discord.com/api/webhooks/…"}} と書くか、環境変数 {WEBHOOK_ENV} に入れてください')
