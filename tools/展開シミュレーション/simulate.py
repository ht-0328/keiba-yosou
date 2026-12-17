"""展開の予測を、ブラウザだけで再生できる HTML にする。"""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parents[1] / "reports" / "展開シミュレーション"
sys.path.insert(0, str(HERE.parent))

from 共通 import db, keys, race  # noqa: E402


def display_race(data: dict) -> dict:
    """コース上の表示だけに使う設定。中山芝2500m以外は模式図の仮の寸法。"""
    distance = data["distance"]
    course = data.get("course", "")
    if data["surface"] not in ("芝", "ダート") or "直線" in course or distance < 1000:
        raise ValueError("この表示はコーナーのある中央の平地レース用です")
    nakayama = data["venue"] == "中山" and distance == 2500 and data["surface"] == "芝"
    return {
        **data,
        "straight": 310 if nakayama else min(350, round(distance * 0.26)),
        "lap": 1667.1 if nakayama else 1650,
        "left": "左" in course,
        "nakayama2500": nakayama,
    }


def render_html(races: list[dict]) -> str:
    """文字列に含まれるHTMLをデータとして保持し、外部ファイルを読まない1枚にする。"""
    if not races:
        raise ValueError("表示するレースがありません")
    payload = json.dumps([display_race(item) for item in races], ensure_ascii=False, allow_nan=False)

    def read(name: str) -> str:
        return (HERE / name).read_text(encoding="utf-8")

    source = "\n".join(read(name) for name in ("scenario.js", "horse.js", "course.js", "player.js"))
    template = read("replay.html").replace("/* STYLE */", read("replay.css")).replace("/* CODE */", source)
    return template.replace("RACE_DATA", payload.replace("<", "\\u003c"))


def resolve_id(day: str, venue: str, number: int) -> str:
    with db.open_db(None) as con:
        return race.resolve_rid(con, day, venue, number)


def choose_race() -> tuple[str, bool]:
    day = date.fromisoformat(input("開催日（例 2025-12-28） > ").strip())
    venue = input("競馬場（例 中山） > ").strip()
    number = int(input("レース番号（例 11） > ").strip())
    return resolve_id(day.isoformat(), venue, number), day < date.today()


def read_race(rid: str, historical: bool, timing: str | None) -> dict:
    keys.split_rid(rid)
    if historical:
        from 展開シミュレーション.historical import load_historical_race
        return load_historical_race(rid, timing or "day_before")
    from 展開シミュレーション.race_source import load_race
    return load_race(rid, timing)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rid", nargs="*", help="16桁のレースID（複数指定でレース切り替え）")
    parser.add_argument("--date", help="開催日 YYYY-MM-DD")
    parser.add_argument("--venue", help="競馬場名またはコード")
    parser.add_argument("--race", type=int, help="レース番号")
    parser.add_argument("--timing", choices=("thursday", "day_before", "race_day"), help="モデルの時点")
    parser.add_argument("--historical", action="store_true", help="年別検証で保存した学習外予測を使用（既定は前日）")
    parser.add_argument("--choose", action="store_true", help="対話形式でレースを選択。過去日は年別検証の予測を使用")
    parser.add_argument("--open", action="store_true", help="作成後にブラウザで開く")
    args = parser.parse_args()
    has_parts = any(v is not None for v in (args.date, args.venue, args.race))
    if sum((args.choose, bool(args.rid), has_parts)) != 1:
        parser.error("rid、--date --venue --race の組、--choose のいずれかでレースを選んでください")
    try:
        if args.choose:
            rid, past = choose_race()
            args.rid = [rid]
            args.historical = past or args.historical
        if has_parts:
            if not (args.date and args.venue and args.race):
                parser.error("--date --venue --race を一緒に指定してください")
            args.rid = [resolve_id(args.date, args.venue, args.race)]
        races = [read_race(rid, args.historical, args.timing) for rid in dict.fromkeys(args.rid)]
        html = render_html(races)
        name = "index" if len(races) > 1 else races[0]["race_id"]
        path = OUTPUT / f"{name}.html"
        OUTPUT.mkdir(parents=True, exist_ok=True)
        path.write_text(html, encoding="utf-8")
    except (ValueError, LookupError, OSError) as exc:
        parser.error(str(exc))
    print(path)
    if args.open:
        webbrowser.open(path.resolve().as_uri())


if __name__ == "__main__":
    main()
