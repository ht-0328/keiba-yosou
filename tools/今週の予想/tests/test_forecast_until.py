"""今週の予想の入口（forecast.py）の ``--until``（発走前の通知の朝の準備が、全レースの予想を打ち切る時刻）。"""

from __future__ import annotations

from datetime import datetime

from 今週の予想 import forecast


def test_until_は時刻として読む() -> None:
    args = forecast.build_parser().parse_args(["--date", "2026-12-12", "--skip-saved", "--until", "2026-12-12T09:26"])
    assert args.until == datetime(2026, 12, 12, 9, 26)
    assert forecast.build_parser().parse_args(["--date", "2026-12-12"]).until is None


def test_打ち切りの時刻を過ぎたら残りのレースは予想しない() -> None:
    assert forecast._past_until(datetime(2000, 1, 1, 9, 26))
    assert not forecast._past_until(datetime(2999, 1, 1, 9, 26))
    assert not forecast._past_until(None)
