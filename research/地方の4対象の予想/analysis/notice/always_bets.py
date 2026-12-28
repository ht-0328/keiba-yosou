"""必ず買い目を出す対象（交流重賞・高知ファイナル）の守り: 決め方を順に試し、検査に通った最初の判断を返す。

1つ目がふだんの方式、2つ目からは前もって確かめた代わりの方式。途中で例外が起きても、次を試す。
全部だめなとき（出走馬の表が無いなど、有効な買い目を作れないとき）だけ、理由を全部付けて止まる。馬番やオッズは作らない。
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from dataclasses import replace

import base
import decision


class NoValidBet(RuntimeError):
    """どの方式でも有効な買い目を作れなかった。"""


def decide(attempts: Sequence[tuple[str, Callable[[], decision.Decision]]], frames: dict[int, int], sold: Collection[str]) -> decision.Decision:
    """``attempts`` は（方式の名前, 判断を返す関数）の並び。2つ目からを使ったら kind を 代替 にし、その理由を先頭に足す。"""
    failed: list[str] = []
    for at, (name, make) in enumerate(attempts):
        try:
            made = make()
        except Exception as error:  # noqa: BLE001  どんな失敗でも次の方式を試す（理由は残す）
            failed.append(f"{name}: {type(error).__name__} {error}")
            continue
        found = decision.problems(made, frames, sold)
        if made.target not in base.ALWAYS:
            raise ValueError(f"必ず買い目を出す対象ではない: {made.target}")
        if found:
            failed.append(f"{name}: {'／'.join(found)}")
            continue
        return made if at == 0 else replace(made, kind=decision.FALLBACK, reasons=[f"ふだんの方式を使えなかったので「{name}」で出した", *made.reasons])
    raise NoValidBet("有効な買い目を作れない。" + "。".join(failed))
