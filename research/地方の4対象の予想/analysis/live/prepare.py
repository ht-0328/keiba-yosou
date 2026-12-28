"""朝の準備: 本番の作業フォルダの表とモデルを、前の日までのレースで作り直す。発走前の通知が、朝に別のプロセスとして1回動かす。

    prepare.py --day 2026-12-29                          # その日のレースの前に、12/28 までの表とモデルを作る
    prepare.py --day 2026-12-29 --until 2026-12-29T10:30 # その時刻までに終わりそうな段だけを流す（残りは、前に作った表のまま）
    prepare.py --day 2026-12-29 --force                  # その日の準備が済んでいても、やり直す

- 流す段は、並行記録（analysis/parallel/run.py）と同じ部品。置き場だけが違う（環境変数 LOCAL4_LIVE で、本番/作業 になる）。
  取り出し（p03）→ 事実表と材料（morning_facts.py）→ 能力の予想（p06）→ オッズの断片と断面（p07・p08）→ 対象ごとの段（decide_<対象>。月・四半期・年ごとのモデルの学び直しと、
  前の日までの予想の表の書き足しをする。ここで書く判断の記録は使わない）→ その日のモデルの用意（warm.py。月・四半期・年の初めの日に、その区切りのモデルを学んでおく）。
  能力の予想の年ごとのモデルは、材料の表のあとに、その日の年の分を学んでおく（p06 の --learn。年の初めの日だけ学ぶ）。
- 元DB は読むだけ。通知が朝の準備の中で動かすので、取り込みとはぶつからない。
- 済んだ段は、作業フォルダの「朝の準備.json」に残す。同じ日にもう一度起動されたら（通知の起動し直し）、済んだ段は飛ばす。
- どこかの段が失敗したら、そこで止めて終了コード 1（発走前の判断は、前に作った表で動く）。時間切れで流さなかった段があれば、終了コード 0 で、その旨を出す。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import date, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import live_places  # noqa: E402

PARALLEL = live_places.ANALYSIS / "parallel"
#: その日の年の、能力の予想のモデルを学んでおく段（もうあれば、すぐ終わる。年の初めの日だけ、時間がかかる）と、対象ごとのモデルの用意の段の名前の頭。
YEAR_MODELS, WARM = "p06_learn", "warm "
#: 段（名前, ファイル, その段を始めるのに残っていてほしい秒）。秒は、ふだんかかる長さに余裕を足したもの。月の初めの学び直しは、これより延びることがある。
#: 対象ごとの段は、その日のレースの早い対象から（ばんえい・南関東は毎日のようにレースがある）。
STEPS: tuple[tuple[str, Path, int], ...] = (
    ("p03_extract", PARALLEL / "p03_extract.py", 90), ("facts", HERE / "morning_facts.py", 300), (YEAR_MODELS, PARALLEL / "p06_abilities.py", 60), ("p06_abilities", PARALLEL / "p06_abilities.py", 60),
    ("p07_fragments", PARALLEL / "p07_fragments.py", 90), ("p08_snapshots", PARALLEL / "p08_snapshots.py", 90),
    ("decide_banei", PARALLEL / "decide_banei.py", 120), ("warm ばんえい", HERE / "warm.py", 60), ("decide_south", PARALLEL / "decide_south.py", 540), ("warm 南関東", HERE / "warm.py", 60),
    ("decide_kochi", PARALLEL / "decide_kochi.py", 200), ("warm 高知ファイナル", HERE / "warm.py", 60), ("decide_graded", PARALLEL / "decide_graded.py", 180), ("warm 交流重賞", HERE / "warm.py", 60),
)
MARKER = "朝の準備.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--day", default=date.today().isoformat(), help="開催日 YYYY-MM-DD（その前の日までの表を作る。既定: 今日）")
    parser.add_argument("--until", default=None, help="この時刻（YYYY-MM-DDTHH:MM）までに終わりそうな段だけを流す")
    parser.add_argument("--force", action="store_true", help="その日の準備が済んでいても、やり直す")
    return parser


def read_marker(path: Path, day: str) -> list[str]:
    """その日に済んだ段の名前。"""
    if not path.exists():
        return []
    saved = json.loads(path.read_text(encoding="utf-8"))
    return list(saved.get("済んだ段", [])) if saved.get("開催日") == day else []


def write_marker(path: Path, day: str, done: list[str]) -> None:
    path.write_text(json.dumps({"開催日": day, "済んだ段": done, "時刻": f"{datetime.now():%Y-%m-%d %H:%M:%S}"}, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")


def words_of(name: str, day: str) -> list[str]:
    """その段に渡す引数（年のモデルを学ぶ段には年、対象ごとのモデルの用意の段には対象と開催日）。"""
    if name == YEAR_MODELS:
        return ["--learn", day[:4]]
    return [name.removeprefix(WARM), day] if name.startswith(WARM) else []


def in_time(need: int, until: datetime | None, now: datetime) -> bool:
    return until is None or (until - now).total_seconds() >= need


def main() -> int:
    args = build_parser().parse_args()
    day = date.fromisoformat(args.day).isoformat()
    until = datetime.fromisoformat(args.until) if args.until else None
    env = live_places.environment(day)
    live_places.enter(day)
    work = Path(json.loads(subprocess.run([sys.executable, "-W", "ignore", str(HERE / "where.py")], env=env, capture_output=True, text=True, encoding="utf-8", check=True).stdout)["作業"])
    marker = work / MARKER
    done = [] if args.force else read_marker(marker, day)
    print(f"4対象の朝の準備: {day} の前の日まで（置き場 {work}・済んだ段 {len(done)}）", flush=True)
    for name, path, need in STEPS:
        if name in done:
            continue
        if not in_time(need, until, datetime.now()):
            print(f"時間が足りないので、{name} からあとは流しません（前に作った表のまま続けます）", flush=True)
            return 0
        started = time.perf_counter()
        print(f"== {name}（{datetime.now():%H:%M:%S}）", flush=True)
        result = subprocess.run([sys.executable, "-u", "-W", "ignore", str(path), *words_of(name, day)], env=env, stdin=subprocess.DEVNULL)
        if result.returncode:
            print(f"{name} で止まりました（終了コード {result.returncode}）", flush=True)
            return 1
        print(f"   {time.perf_counter() - started:.0f} 秒", flush=True)
        done.append(name)
        write_marker(marker, day, done)
    print("4対象の朝の準備が終わりました", flush=True)
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
