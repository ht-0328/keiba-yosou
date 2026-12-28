"""事実表（地方と中央）を、元DB の写しから作り直し、オッズを使わない材料の表を作り直す（前の研究の a01_features.py と同じ部品）。

- 事実表は、通知が毎朝作る写しと同じ道具（tools/発走前の通知/warm_facts.py）を、自分の元DB の写しに当てて作る。通知の朝の写しには頼らない
  （パソコンを切っていた日は朝の写しが無い。中央の写しは開催日にしか作られない）。入れるのは、終わりの日の次の日（END）より前の、確定した成績の行。
- 置き場は 作業/事実表/。通知の写しの置き場（reports/発走前の通知/事実表の写し）は読みも書きもしない（道具が、同じ置き場の古い写しを消すため）。
- 「新しい材料」（a54）は、4対象の予想が使わないので作り直さない（高知の「相手」の組は、決めた方式で外してある）。
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import places
import a01_features
import base
import common

WARM = base.PROJECT / "tools" / "発走前の通知" / "warm_facts.py"
FOLDER = places.WORK / "事実表"
#: 名前 → （元DB の写し, 道具に足す引数, 部品が読む事実表の置き場）。部品が読む名前のまま、中身だけ新しくする。
SOURCES = {"地方": (base.NV_COPY, ["--local"], common.FACTS), "中央": (places.JV_COPY, [], base.DATA / "facts-jra.parquet")}


def build(copy: Path, extra: list[str], end: str, folder: Path = FOLDER) -> Path:
    """``end`` より前の行の事実表を作って、そのファイルを返す。元DB の写しが前と同じなら、道具は作り直さない。"""
    subprocess.run([sys.executable, "-W", "ignore", str(WARM), *extra, "--day", end, "--facts-cache", str(folder), "--db", str(copy)], check=True, stdin=subprocess.DEVNULL)
    path = folder / f"{copy.stem}-{end}.parquet"
    if not path.exists():
        raise SystemExit(f"事実表を作れませんでした: {path}")
    return path


def main() -> None:
    end = places.must_be_parallel()
    common.lower_priority()
    for name, (copy, extra, goal) in SOURCES.items():
        shutil.copy2(build(copy, extra, end), goal)
        print(f"{name}の事実表: {goal.name}", flush=True)
    if "--facts-only" not in sys.argv:
        a01_features.main()


if __name__ == "__main__":
    main()
