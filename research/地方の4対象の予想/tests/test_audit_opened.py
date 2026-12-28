"""監査で最後の評価の期間を読む前の確かめ（親が開けた記録があり、方式の文書が変わっていないときだけ通る）。"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "analysis"
sys.path[:0] = [str(ROOT), str(ROOT / "audit")]

import final_gate  # noqa: E402
import opened  # noqa: E402


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(final_gate, "_opened", set())
    final_gate.plan_file("試し", tmp_path).write_text("方式", encoding="utf-8")
    return tmp_path


def record(folder: Path) -> None:
    mark = hashlib.sha256("方式".encode()).hexdigest()[:16]
    (folder / "開けた記録.csv").write_text(f"2026-12-28 20:00:00,試し,{mark},親\n", encoding="utf-8")


def test_開けた記録が無ければ止まる(folder: Path) -> None:
    with pytest.raises(PermissionError):
        opened.confirm("試し", folder)
    assert not final_gate._opened


def test_開けたあとに文書が変わっていれば止まる(folder: Path) -> None:
    record(folder)
    final_gate.plan_file("試し", folder).write_text("直した方式", encoding="utf-8")
    with pytest.raises(PermissionError):
        opened.confirm("試し", folder)


def test_記録と文書が合えば読め_記録は増やさない(folder: Path) -> None:
    record(folder)
    before = (folder / "開けた記録.csv").read_bytes()
    opened.confirm("試し", folder)
    final_gate.check("試し")
    assert (folder / "開けた記録.csv").read_bytes() == before
