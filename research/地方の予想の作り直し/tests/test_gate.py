"""見張りの判断（通知が待っている間だけ計算を動かす）を、架空の記録の行で確かめる。"""

from __future__ import annotations

from datetime import datetime

from 地方の予想の作り直し.analysis import gate

WAITING = "19:46:19 架空 10R（20:20 発走）: 20:10 まで待ちます（あと 24 分）"
WORKING = "20:10:23 2026122755160510 の予想（当日の時点）を始めます"
DONE = "21:20:05 2026-12-27 の成績: 投稿しました"


def at(hour: int, minute: int, second: int = 0) -> datetime:
    return datetime(2026, 12, 27, hour, minute, second)


def test_待ちの時刻まで間があれば動かし_近づいたら止める():
    assert gate.allowed(WAITING, at(20, 0)) == (True, False)
    assert gate.allowed(WAITING, at(20, 8, 44)) == (True, False)          # あと 76 秒
    assert gate.allowed(WAITING, at(20, 8, 46)) == (False, False)         # あと 74 秒
    assert gate.allowed(WAITING, at(20, 11)) == (False, False)            # 待ちの時刻を過ぎた（通知が動いている）


def test_待ち以外の行は止める():
    assert gate.allowed(WORKING, at(20, 10, 30)) == (False, False)
    assert gate.allowed("", at(20, 10, 30)) == (False, False)


def test_成績を投稿したら_動かして終わる():
    assert gate.allowed(DONE, at(21, 21)) == (True, True)


def test_通知が2つあれば_どちらも待ちのときだけ動かす():
    assert gate.allowed_all([WAITING, WAITING], at(20, 0)) == (True, False)
    assert gate.allowed_all([WAITING, WORKING], at(20, 0)) == (False, False)
    assert gate.allowed_all([WAITING, DONE], at(20, 0)) == (True, False)          # 片方が終わっても、もう片方が残っていれば見張りを続ける
    assert gate.allowed_all([DONE, DONE], at(21, 21)) == (True, True)


def test_記録がまだ無い通知は_夜は動いていないと見て_朝の起動の時間帯は止める():
    assert gate.allowed_all([None, None], at(3, 0)) == (True, False)              # 夜: 動かす。見張りは続ける
    assert gate.allowed_all([None, None], at(8, 25)) == (False, False)            # 起動の時間帯: 止める
    assert gate.allowed_all([WAITING.replace("20:10", "10:30"), None], at(8, 45)) == (False, False)
    assert gate.allowed_all([None, None], at(9, 0)) == (True, True)               # 起動の時間帯を過ぎても無い: 今日は通知が動かない
    assert gate.allowed_all([DONE, None], at(21, 30)) == (True, True)


def test_開催の無い日の通知は_仕事を終えたと見る():
    empty = "08:30:18 2026-12-28 に予想するレースがありません（出馬表が DB に無ければ、jvstore sync か nvstore sync で取り込む）"
    assert gate.allowed(empty, at(13, 0)) == (True, True)
    assert gate.allowed_all([WAITING, empty], at(20, 0)) == (True, False)
