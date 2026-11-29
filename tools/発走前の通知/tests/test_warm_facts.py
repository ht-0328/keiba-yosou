"""warm_facts.py（朝の準備で事実表の写しを作る）のテスト。合成DB に当てて、写しのファイルができ、2回目は作り直さないことを確かめる。"""

from __future__ import annotations

from pathlib import Path

import pytest

from 発走前の通知 import warm_facts


def test_写しを作り_2回目は写しを使う(synth_db: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = tmp_path / "写し"
    args = warm_facts.build_parser().parse_args(["--day", "2024-04-07", "--facts-cache", str(folder), "--db", str(synth_db)])
    warm_facts.main(args)
    first = capsys.readouterr().err
    warm_facts.main(args)
    second = capsys.readouterr().err
    assert (folder / "synth-2024-04-07.parquet").is_file()
    assert "全部作りました" in first and "写し" in second and "全部" not in second
