"""OddsSnapshotFetcher（1レースの全券種のオッズを元の記録のまま残す）のテスト。jvstore は動かさない。"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from 発走前の通知.odds_snapshot_fetcher import OddsSnapshotFetcher

RID = "2025041905010101"


class _Run:
    """jvstore の代わり。``--save-raw`` のフォルダに、受け取った記録を書いたことにする。"""

    def __init__(self, data: bytes | None = b"O1...", returncode: int = 0, late: bool = False) -> None:
        self.commands: list[list[str]] = []
        self._data = data
        self._returncode = returncode
        self._late = late

    def __call__(self, command, **options) -> subprocess.CompletedProcess:
        self.commands.append(list(command))
        options["stdout"].write("jvstore の出力\n")
        if self._late:
            raise subprocess.TimeoutExpired(command, 30)
        if self._data is not None:
            (Path(command[command.index("--save-raw") + 1]) / f"0B30{RID}.rtd").write_bytes(self._data)
        return subprocess.CompletedProcess(command, self._returncode)


class _Link:
    """JV-Link を使う順番の代わり。取った・離したを覚える。"""

    def __init__(self) -> None:
        self.events: list[str] = []

    def __enter__(self) -> None:
        self.events.append("取る")

    def __exit__(self, *_) -> None:
        self.events.append("離す")


def _places(folder: Path) -> tuple[Path, Path]:
    day = folder / "20250419"
    day.mkdir()
    return day / f"0B30-{RID}-30分前.rtd", folder / "記録.log"


def test_元の記録をそのままファイルに置き_元DBの名前は渡さない(tmp_path: Path) -> None:
    run, link = _Run(), _Link()
    target, log = _places(tmp_path)
    assert OddsSnapshotFetcher(link=link, store_project=Path("store"), run=run, uv="uv").fetch(RID, target, log) is True
    assert target.read_bytes() == b"O1..."
    command = run.commands[0]
    assert command[:8] == ["uv", "run", "--project", "store", "jvstore", "rt", "--dataspec", "0B30"]
    assert command[command.index("--key") + 1] == RID
    assert "--db" not in command and "--out" in command          # --out も --db も無いと、jvstore は元DB に書く
    assert link.events == ["取る", "離す"]
    assert [path.name for path in target.parent.iterdir()] == [target.name]      # 受け取り用のフォルダは残さない
    assert log.read_text(encoding="utf-8") == "jvstore の出力\n"


def test_発表がまだ無ければ_何も置かずにFalse(tmp_path: Path) -> None:
    target, log = _places(tmp_path)
    assert OddsSnapshotFetcher(store_project=Path("store"), run=_Run(data=None), uv="uv").fetch(RID, target, log) is False
    assert list(target.parent.iterdir()) == []


@pytest.mark.parametrize("run", [_Run(returncode=1), _Run(late=True)])
def test_失敗と時間切れは例外にし_順番は必ず離す(run: _Run, tmp_path: Path) -> None:
    target, log = _places(tmp_path)
    link = _Link()
    with pytest.raises(RuntimeError):
        OddsSnapshotFetcher(link=link, store_project=Path("store"), run=run, uv="uv").fetch(RID, target, log)
    assert link.events == ["取る", "離す"]
    assert list(target.parent.iterdir()) == []
