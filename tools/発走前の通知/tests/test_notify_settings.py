"""NotifySettings（ウェブフック URL・何分前か・自動購入の見張りの道具）のテスト。URL とフォルダは架空。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from 発走前の通知.notify_settings import SETTINGS_FILE, WEBHOOK_ENV, NotifySettings


def test_設定ファイルから読む(tmp_path: Path) -> None:
    (tmp_path / SETTINGS_FILE).write_text(json.dumps({"webhook_url": "https://example.invalid/hook", "minutes_before": 12}), encoding="utf-8")
    settings = NotifySettings.load(tmp_path, environ={})
    assert settings.require_webhook(tmp_path) == "https://example.invalid/hook"
    assert settings.minutes_before == 12
    assert settings.win5_minutes_before == 25
    (tmp_path / SETTINGS_FILE).write_text(json.dumps({"win5_minutes_before": 30}), encoding="utf-8")
    assert NotifySettings.load(tmp_path, environ={}).win5_minutes_before == 30


def test_自動購入の見張りの道具は_書いたときだけ入る(tmp_path: Path) -> None:
    assert NotifySettings.load(tmp_path, environ={}).auto_buy_project == ""
    (tmp_path / SETTINGS_FILE).write_text(json.dumps({"auto_buy_project": "C:/tools/自動投票"}), encoding="utf-8")
    settings = NotifySettings.load(tmp_path, environ={})
    assert settings.auto_buy_project == "C:/tools/自動投票"
    assert settings.auto_buy_program == ("python", "auto_buy.py", "--buy")
    body = {"auto_buy_project": "C:/tools/自動投票", "auto_buy_program": ["python", "auto_buy.py", "--dry-run"]}
    (tmp_path / SETTINGS_FILE).write_text(json.dumps(body), encoding="utf-8")
    assert NotifySettings.load(tmp_path, environ={}).auto_buy_program == ("python", "auto_buy.py", "--dry-run")


def test_環境変数が設定ファイルより優先(tmp_path: Path) -> None:
    (tmp_path / SETTINGS_FILE).write_text(json.dumps({"webhook_url": "https://example.invalid/file"}), encoding="utf-8")
    settings = NotifySettings.load(tmp_path, environ={WEBHOOK_ENV: "https://example.invalid/env"})
    assert settings.webhook_url == "https://example.invalid/env"
    assert settings.minutes_before == 10


def test_URLが無ければ書く場所を添えて止まる(tmp_path: Path) -> None:
    settings = NotifySettings.load(tmp_path, environ={})
    assert settings.webhook_url == ""
    with pytest.raises(FileNotFoundError, match=SETTINGS_FILE):
        settings.require_webhook(tmp_path)


def test_ボットの合言葉は_ファイルか環境変数から読み_表示に出さない(tmp_path: Path) -> None:
    assert NotifySettings.load(tmp_path, environ={}).bot_token == ""
    (tmp_path / "bot_token.txt").write_text("ファイルの合言葉\n", encoding="utf-8")
    settings = NotifySettings.load(tmp_path, environ={})
    assert settings.bot_token == "ファイルの合言葉" and settings.day_thread and settings.thread_member_ids == ()
    assert "ファイルの合言葉" not in repr(settings)
    assert NotifySettings.load(tmp_path, environ={"KEIBA_DISCORD_BOT_TOKEN": "環境の合言葉"}).bot_token == "環境の合言葉"
    (tmp_path / SETTINGS_FILE).write_text(json.dumps({"day_thread": False, "thread_member_ids": [123]}), encoding="utf-8")
    settings = NotifySettings.load(tmp_path, environ={})
    assert not settings.day_thread and settings.thread_member_ids == ("123",)
