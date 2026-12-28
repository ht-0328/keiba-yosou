"""対象ごとのフォルダにある同じ名前の部品（``strategy.py`` など）が、テストのファイルどうしで混ざらないようにする。

テストのファイルを読み込む前に、``analysis/`` の下から読み込んだ部品と検索の順番を元に戻し、読み込んだあとの様子を覚える。
そのファイルのテストを動かす間だけ、覚えた様子に戻す（関数の中で初めて読み込む部品も、正しいフォルダから入る）。
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
START = list(sys.path)
_seen: dict[Path, tuple[list[str], dict[str, ModuleType]]] = {}


def parts() -> dict[str, ModuleType]:
    """``analysis/`` の下から読み込んだ部品。"""
    return {name: module for name, module in list(sys.modules.items()) if getattr(module, "__file__", None) and ANALYSIS in Path(module.__file__).parents}


def clear() -> None:
    for name in parts():
        del sys.modules[name]
    sys.path[:] = START


def pytest_collectstart(collector: pytest.Collector) -> None:
    if not isinstance(collector, pytest.Module) or collector.path.parent != Path(__file__).resolve().parent:
        return
    clear()
    try:
        collector.obj  # noqa: B018  ここで読み込ませる。読み込みの失敗は、このあとの通常の収集が報告する
    except BaseException:  # noqa: BLE001
        return
    _seen[collector.path] = (list(sys.path), parts())
    clear()


@pytest.fixture(autouse=True, scope="module")
def own_parts(request: pytest.FixtureRequest) -> Iterator[None]:
    path, modules = _seen.get(request.path, (START, {}))
    clear()
    sys.path[:] = path
    sys.modules.update(modules)
    yield
    clear()
