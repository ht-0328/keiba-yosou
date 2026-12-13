"""テスト全体に共通の準備。テストを並列に動かすときの、プロセスの数と分け方を決める。

テストは pytest-xdist で並列に動く（``pyproject.toml`` の ``addopts`` の ``-n auto --dist loadgroup``）。

| 決めること | 決め方 | 理由 |
|---|---|---|
| プロセスの数 | 論理 CPU の半分（``-n 4`` のように数を書けば、そちらを使う） | 残りを、同じパソコンで動く発走前の通知などに空けておく。全部使っても、学習どうしが CPU を取り合って速くならない |
| 並列にしないとき | 動かす対象が1つの ``tests/`` フォルダに収まるとき（ファイル1つ、テスト1件など） | 同じ組は同じプロセスで動くので、並列にしてもプロセスを立ち上げる時間が増えるだけ |
| 分け方 | ``tests/`` フォルダごと。同じフォルダのテストは、同じプロセスで順に動く | 下の説明 |

``tests/`` フォルダごとに分ける理由: 予想モデルのテストは、架空の1シーズンの学習データや学習済みのモデルを、
フォルダの ``conftest.py`` で1回だけ作って使い回している（``scope="session"``）。作ったものはプロセスをまたいで
使い回せないので、ファイルごとやテストごとに分けると、同じ学習を何個ものプロセスでやり直すことになり、かえって遅い。

いつでも並列をやめたいときは ``-n 0`` を付ける（``-s`` で出力を見るときなど）。``--pdb`` を付けたときは、
pytest-xdist が自分で並列をやめる。

テストは合成 DB だけを使うので、本物のスピード指数のとっておき（``reports/能力指数/cache/``。発走前の通知も読む）に書いてはいけない。
とっておく場所を渡し忘れたテストは、書く前に失敗させる（``keep_real_figure_cache``）。
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest

from 共通.ability import figure_cache

#: テストを置くフォルダの名前。
_TESTS_FOLDER = "tests"
#: 並列に動かすプロセスの数を、論理 CPU の数の何分の1にするか。
_CPU_SHARE = 2
#: 並列にしないときのプロセスの数。
_NO_WORKERS = 0


def pytest_xdist_auto_num_workers(config: pytest.Config) -> int:
    """``-n auto`` のときのプロセスの数。対象が1つの組に収まるなら並列にせず、ほかは論理 CPU の半分（少なくとも 1）。"""
    base = config.invocation_params.dir
    groups = {_tests_owner((base / argument.split("::")[0]).resolve(), config.rootpath) for argument in config.args}
    if len(groups) == 1 and None not in groups:
        return _NO_WORKERS
    return max(1, (os.cpu_count() or 1) // _CPU_SHARE)


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """テストに、並列に動かすときの組（``xdist_group``）を付ける。同じ組は同じプロセスで動く。

    pytest-xdist は同じフックの中で組の印を読むので、それより先に付ける（``tryfirst``）。
    あとから付けると印が読まれず、テストが1件ずつばらばらのプロセスに配られる。
    """
    for item in items:
        group = _tests_owner(item.path, config.rootpath) or item.path.parent.as_posix()
        item.add_marker(pytest.mark.xdist_group(group))


def _tests_owner(path: Path, root: Path) -> str | None:
    """``tests/`` フォルダの中のパスから、組の名前（``tests/`` の親までのパス。例: ``src/yosou/shared``）を返す。

    ``tests/`` フォルダの中に無いパス（``tools`` のように、中に組がいくつもあるフォルダなど）は ``None``。
    """
    if not path.is_relative_to(root):
        return None
    parts = path.relative_to(root).parts
    if _TESTS_FOLDER not in parts:
        return None
    return "/".join(parts[: parts.index(_TESTS_FOLDER)])


@pytest.fixture(autouse=True, scope="session")
def keep_real_figure_cache() -> Iterator[None]:
    """テストが、本物のスピード指数のとっておき（``figure_cache.DEFAULT_FOLDER``）に書こうとしたら、書く前に失敗させる。

    スピード指数を使う部品は、とっておく場所を省くと本物の場所を使う。テストが合成 DB で動かすと、DB が違うので作り直して
    本物のファイルを合成データで上書きしてしまう（発走前の通知が次に読むときに 1〜2分かけて作り直すことになる）。
    テストでは、とっておく場所に一時フォルダを渡す。
    """
    real = figure_cache.DEFAULT_FOLDER.resolve()
    write = figure_cache.FigureCache._write

    def guarded(cache: figure_cache.FigureCache, frame: pd.DataFrame, stamp: dict) -> None:
        if Path(cache._folder).resolve() == real:
            raise AssertionError(
                f"テストが本物のスピード指数のとっておき（{real}）に書こうとしました。とっておく場所に一時フォルダを渡してください"
            )
        write(cache, frame, stamp)

    figure_cache.FigureCache._write = guarded
    yield
    figure_cache.FigureCache._write = write
