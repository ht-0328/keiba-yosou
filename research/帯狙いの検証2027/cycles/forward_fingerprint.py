"""入口: 固定した値（モデルと重み）の指紋を書く／今のファイルが指紋と同じかを確かめる。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/forward_fingerprint.py          # 指紋と同じかを確かめる（違えば終了コード 1）
    uv run python research/帯狙いの検証2027/cycles/forward_fingerprint.py --write  # 指紋を書く（固定した日に1回だけ。もうあれば書かない）
    uv run python research/帯狙いの検証2027/cycles/forward_fingerprint.py --add    # 同じ日にあとから固定したファイルの指紋だけを足す

固定した値そのもの（``reports/帯狙い/2027検証/固定した値/``）は Git の対象外なので、あとから差し替えていないことを、
Git に入れた指紋（ファイルごとの SHA-256）で確かめられるようにする。封をした期間を数える入口は、数える前にこの確かめを通す。
足せるのは固定した日のうちだけで、前からの指紋は書き直さない（封をした期間が始まってから、案を足したり差し替えたりできないようにする）。
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.cycles.forward_freeze import FOLDER  # noqa: E402
from 帯狙いの検証2027.cycles.research_period import FIX_DAY  # noqa: E402

#: 指紋の置き場所（Git に入れる）。
FINGERPRINT = Path(__file__).resolve().parents[1] / "固定した値の指紋.json"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    if "--write" in sys.argv[1:]:
        if FINGERPRINT.exists():
            raise SystemExit("指紋はもう書いてあります（書き直しません）")
        _write(fingerprints(FOLDER))
        return
    recorded = json.loads(FINGERPRINT.read_text(encoding="utf-8"))["ファイル"]
    if "--add" in sys.argv[1:]:
        if date.today() > FIX_DAY:
            raise SystemExit(f"固定した日（{FIX_DAY}）を過ぎているので、もう足せません")
        _write(with_new_files(FOLDER, recorded))
        return
    gaps = changed_files(FOLDER, recorded)
    print("固定した値は指紋と同じです" if not gaps else f"指紋と違うファイル: {gaps}")
    raise SystemExit(1 if gaps else 0)


def fingerprints(folder: Path) -> dict[str, str]:
    """``folder`` の全部のファイルの名前 → SHA-256。"""
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(folder.iterdir()) if path.is_file()}


def changed_files(folder: Path, expected: dict[str, str]) -> list[str]:
    """指紋と違う・無くなった・増えたファイルの名前。"""
    now = fingerprints(folder)
    return sorted(name for name in set(now) | set(expected) if now.get(name) != expected.get(name))


def with_new_files(folder: Path, recorded: dict[str, str]) -> dict[str, str]:
    """指紋 ``recorded`` に、まだ載っていないファイルの分だけを足したもの。前からのファイルが変わっているか無くなっていれば ``ValueError``。"""
    now = fingerprints(folder)
    broken = sorted(name for name, value in recorded.items() if now.get(name) != value)
    if broken:
        raise ValueError(f"前に固定したファイルが、指紋と違う: {broken}")
    return now


def _write(files: dict[str, str]) -> None:
    FINGERPRINT.write_text(json.dumps({"固定した日": FIX_DAY.isoformat(), "ファイル": files}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("指紋を書きました", FINGERPRINT)


if __name__ == "__main__":
    main()
