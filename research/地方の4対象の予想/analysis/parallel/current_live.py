"""今の方式（本番の通知が実際に出した買い目）を、通知の記録（JSON）から読んで、判断の形にする。読むだけで、通知の置き場には何も書かない。

読み方は audit/a07_current_method.py と同じ（地方の 直前.json の「買う馬」・高知ファイナル.json の「買い目」・ばんえいの .json の「picks」。どれも1点 100 円として数える）。
- 記録があって買い目のあるレースは「通常」、記録があって買い目の無いレースは「見送り」、記録の無いレース（パソコンが止まっていた・通知が間に合わなかった）は「作れない」。
- 通知が買い目を出すのは発走の 10 分ほど前なので、買う時刻は 10 分前として記録する。
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path

import places

sys.path.insert(0, str(places.HERE.parent / "audit"))

import a07_current_method as current  # noqa: E402
import base  # noqa: E402
import decision  # noqa: E402

NAME, MINUTES, STAKE = places.CURRENT_METHOD, 10, 100
NO_RECORD, NO_BETS = "通知の記録が無い", "通知は買い目を出さなかった"
#: 対象 → （記録のファイルの形, 買い目の読み方）。
READERS = {base.GRADED: ("地方/{day}/{race}.直前.json", current.local_bets), base.KOCHI_FINAL: ("地方/{day}/{race}.高知ファイナル.json", current.kochi_bets),
           base.BANEI: ("ばんえい/{day}/{race}.json", current.banei_bets), base.SOUTH: ("地方/{day}/{race}.直前.json", current.local_bets)}


def one(target: str, race_id: str, body: dict) -> decision.Decision:
    """1レースの記録から、判断を作る。同じ組が2回書いてあっても、書いてあるとおりに数える（a07 と同じ）。"""
    bets = [(ticket, int(a), int(b), int(c), STAKE) for _, ticket, a, b, c in READERS[target][1](race_id, body)]
    if not bets:
        return decision.Decision(race_id, target, {}, [], decision.SKIP, "", [NO_BETS])
    return decision.Decision(race_id, target, {}, bets, decision.NORMAL, "", ["通知の記録のまま"])


def decisions(target: str, races: Mapping[str, str], folder: Path = current.NOTIFY) -> tuple[list[decision.Decision], dict[str, str]]:
    """``races``（race_id → 開催日）の、（判断, 記録の無いレース → 理由）。"""
    made, missing = [], {}
    for race, day in races.items():
        path = folder / READERS[target][0].format(day=day, race=race)
        if not path.exists():
            missing[race] = NO_RECORD
            continue
        made.append(one(target, race, json.loads(path.read_text(encoding="utf-8"))))
    return made, missing
