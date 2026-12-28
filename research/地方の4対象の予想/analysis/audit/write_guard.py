"""自分の置き場の外へ書こうとしたら、その場で止める守り（数えるだけの監査で、共有の表やほかの担当の置き場を書き換えないため）。

各対象の部品には、作り置きが古いと自動で作り直して、共有の表や自分のフォルダに書くものがある。ほかの担当の部品を動かす監査の道具は、先に ``install(書いてよい置き場)`` を呼ぶ。
見張るのは、作業フォルダ（リポジトリの並ぶ所）と、手元の時系列オッズの元ファイルの中での、Python の open（書き込み）・消す・名前を変える。``__pycache__`` は見ない。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import base
import raw_odds

WRITES = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
#: 書きかえる出来事の名前 → ファイルの道すじが入っている引数の番号。
CHANGES = {"os.remove": (0,), "os.rename": (0, 1), "os.truncate": (0,), "shutil.rmtree": (0,)}
WATCHED = (base.PROJECT.parent, raw_odds.CACHE.parents[1])


def written(event: str, args: tuple) -> list[str]:
    """この出来事が書きかえるファイルの道すじ。読むだけなら空。"""
    if event == "open":
        path, mode, flags = args
        writes = any(letter in mode for letter in "wax+") if isinstance(mode, str) else bool((flags or 0) & WRITES)
        return [os.fsdecode(path)] if writes and isinstance(path, (str, bytes, os.PathLike)) else []
    return [os.fsdecode(args[at]) for at in CHANGES.get(event, ()) if isinstance(args[at], (str, bytes, os.PathLike))]


def inside(path: str, folder: Path) -> bool:
    """つながり（ジャンクション）をたどった、本当の場所で比べる。"""
    real, root = os.path.normcase(os.path.realpath(path)), os.path.normcase(os.path.realpath(folder))
    return real == root or real.startswith(root + os.sep)


def refused(event: str, args: tuple, allowed: Path) -> str | None:
    """止めるべき書き込みなら、その道すじ。"""
    for path in written(event, args):
        if "__pycache__" not in path and any(inside(path, folder) for folder in WATCHED) and not inside(path, allowed):
            return path
    return None


def install(allowed: Path) -> None:
    """この処理の終わりまで、``allowed`` の外への書き込みを止める（いちど付けたら外せない）。"""
    def watch(event: str, args: tuple) -> None:
        if event != "open" and event not in CHANGES:
            return
        path = refused(event, args, allowed)
        if path:
            raise PermissionError(f"監査の道具は、自分の置き場の外に書かない: {path}")

    sys.addaudithook(watch)
