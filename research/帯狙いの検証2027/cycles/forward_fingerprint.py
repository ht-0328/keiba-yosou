"""入口: 固定した値（モデルと重み）の指紋を書く／今のファイルが指紋と同じかを確かめる。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/forward_fingerprint.py          # 指紋と同じかを確かめる（違えば終了コード 1）
    uv run python research/帯狙いの検証2027/cycles/forward_fingerprint.py --write  # 指紋を書く（固定した日に1回だけ。もうあれば書かない）

固定した値そのもの（``reports/帯狙い/2027検証/固定した値/``）は Git の対象外なので、あとから差し替えていないことを、
Git に入れた指紋（ファイルごとの SHA-256）で確かめられるようにする。封をした期間を数える入口は、数える前にこの確かめを通す。
"""

from __future__ import annotations

import hashlib
import json
import sys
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
        FINGERPRINT.write_text(json.dumps({"固定した日": FIX_DAY.isoformat(), "ファイル": fingerprints(FOLDER)}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print("指紋を書きました", FINGERPRINT)
        return
    gaps = changed_files(FOLDER, json.loads(FINGERPRINT.read_text(encoding="utf-8"))["ファイル"])
    print("固定した値は指紋と同じです" if not gaps else f"指紋と違うファイル: {gaps}")
    raise SystemExit(1 if gaps else 0)


def fingerprints(folder: Path) -> dict[str, str]:
    """``folder`` の全部のファイルの名前 → SHA-256。"""
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(folder.iterdir()) if path.is_file()}


def changed_files(folder: Path, expected: dict[str, str]) -> list[str]:
    """指紋と違う・無くなった・増えたファイルの名前。"""
    now = fingerprints(folder)
    return sorted(name for name in set(now) | set(expected) if now.get(name) != expected.get(name))


if __name__ == "__main__":
    main()
