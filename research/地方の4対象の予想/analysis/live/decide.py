"""発走前に、1レースの判断（印・買い目・推奨度・根拠）を決めた方式で作り、通知の文と記録を書く。発走前の通知が、予想の段で別のプロセスとして動かす。

    decide.py <race_id> --out <記録の JSON>                       # 今のレース（通知が、そのレースの速報と時系列オッズを取り込んだあとに呼ぶ）
    decide.py <race_id> --out <JSON> --until 14                   # 過去のレースで確かめる: 発走 14 分前までの発表だけを見て、結果の列を使わずに作る
    decide.py <race_id> --out <JSON> --until 21 --buy 10          # 同じく、発走 21 分前の発表が、発走 10 分前に届いていたものとして作る

- 4対象でないレースは、何も作らずに終わる（記録に「対象外」とだけ書く。通知は、これまでの文のまま出す）。
- 判断は、対象ごとの本番の部品（live_<対象>.py の decide）が、決めた方式の strategy.decide に、買う時刻に見えている表を渡して作る。
  使う形は発走 14 分前の形、オッズは手元に届いている、いちばん新しい発表（並行記録の「決めた方式（届いた分）」の 10 分前と同じ）。
- 記録には、判断・印の馬の値・使ったオッズの発表・方式の名前・作った時刻・かかった秒・通知の文を残す。馬券は買わない。
  「印」は決めた方式の印（買う馬の印。並行記録と成績の集計が読む）、「見立ての印」は通知に出す印（◎ はレースの型ごとに決め、○▲△△ は勝つ確率の順。notice/outlook_marks.py）。「レースの型」は、その型と ◎ の決め方（notice/race_kind.py）。「単勝の狙い馬」は、南関東・高知ファイナル・交流重賞の、締め切りの見立ての期待値で選んだ馬（notice/close_value.py。いないレースは空）。
- 途中で失敗したら、記録に「失敗」と理由を書いて、終了コード 1 で終わる（通知は、これまでの文に注意書きを添えて出す）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from dataclasses import replace
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import live_places  # noqa: E402

OTHER, UNKNOWN = "対象外", "不明"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("race_id", help="16 桁の race_id")
    parser.add_argument("--out", type=Path, required=True, help="記録を書く JSON")
    parser.add_argument("--until", type=int, default=None, help="過去のレースで確かめる: 発走のこの分数前までの発表だけを見る")
    parser.add_argument("--buy", type=int, default=None, help="買う時刻（発走の何分前か。省くと 10。--until だけを渡すと、その分数を買う時刻にして、決めた方式の断面そのものにする）")
    return parser


def post_minute(text: str) -> int:
    return int(text[:2]) * 60 + int(text[2:])


def save(path: Path, body: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")


def main() -> int:
    args = build_parser().parse_args()
    race_id = args.race_id
    day = f"{race_id[:4]}-{race_id[4:6]}-{race_id[6:8]}"
    live_places.enter(live_places.next_day(day))
    head = {"race_id": race_id, "開催日": day, "作った時刻": f"{datetime.now():%Y-%m-%d %H:%M:%S}", "方式": live_places.METHOD}
    try:
        return decide(args, head)
    except Exception as error:  # noqa: BLE001 — 失敗を記録に残してから終わる（通知が、これまでの文に切り替える）
        traceback.print_exc()
        save(args.out, head | {"対象": head.get("対象", UNKNOWN), "失敗": f"{type(error).__name__}: {error}"[:500]})
        return 1


def decide(args: argparse.Namespace, head: dict) -> int:
    started, race_id, day = time.perf_counter(), head["race_id"], head["開催日"]

    import importlib

    import arrival
    import base
    import live_odds
    import places
    import today
    from live_race import LiveRace

    live_places.must_be_live()
    races = today.refresh(day).set_index("race_id")
    if race_id not in races.index or races.loc[race_id, "target"] == base.OTHER:
        save(args.out, head | {"対象": OTHER})
        return 0
    race = races.loc[race_id]
    target, post, replay = str(race["target"]), post_minute(race["post_time"]), args.until is not None
    head["対象"] = target
    save(args.out, head | {"失敗": "判断の途中で止まった（時間切れ）"})   # 書きかけ。最後まで進めば上書きする。途中で止められたレースは、通知がこれまでの文に切り替える
    buy = args.buy or (args.until if replay else live_places.BUY_MINUTES)
    model = live_places.MODEL_MINUTES
    found = arrival.read(race_id, post, post - args.until if replay else None)
    live_odds.odds._raw = live_odds.LiveOdds(live_odds.odds._raw, race_id, found, model=model if not replay or args.buy else buy, buy=buy)
    places.open_copy(target)
    module = importlib.import_module(live_places.MODULES[target])
    material = module.decide(LiveRace(race_id, day, target, post, found, replay))

    import close_value
    import notice_text
    import place_odds
    from race_facts import RaceFacts

    facts = RaceFacts.read(target, "最後", model if not replay or args.buy else buy)
    if found is not None:          # 文に載せる発表の時刻は、届いていた発表そのものの時刻（形の分に合わせてずらした値ではない）
        facts = replace(facts, ages=facts.ages | {race_id: found.minutes_before})
    sheet = facts.sheet(material)
    made, kind, aimed = material.decision, sheet.race_kind, close_value.pick(sheet.horses, target, race_id)
    body = head | {
        "形": f"K{model}", "買う時刻（分前）": buy, "確かめ（過去のレース）": replay,
        "オッズの発表": None if found is None else {"時刻": f"{found.at // 60:02d}:{found.at % 60:02d}", "発走の何分前": found.minutes_before, "0時からの分": found.at},
        "見出し": {"場": sheet.venue, "R": int(sheet.number), "レース名": sheet.name, "発走": sheet.post},
        "買い目の行": [line.removeprefix("- ") for line in notice_text.bet_lines(sheet)],
        "種類": made.kind, "推奨度": made.confidence, "印": {str(number): mark for number, mark in sorted(made.marks.items())},
        "見立ての印": {str(number): mark for number, mark in sorted(sheet.shown_marks.items())},
        "レースの型": None if kind is None else {"名前": kind.name, "◎": kind.top, "勝つ見込み1位": round(kind.chance, 4), "4番人気以下の勝つ見込みの合計": round(kind.outsiders, 4),
                                             "◎の単勝の期待値": round(kind.value, 4), "文": f"レースの型: {kind.text()}",
                                             "単勝の文": next(iter(notice_text.single_lines(sheet)), None)},   # ◎ の単勝の過去の成績の1行（数えた値が無ければ None）
        # 南関東・高知ファイナル・交流重賞（notice/close_value.py）。「文」は狙い馬の行と、その選び方の過去の成績の行。
        # 「買い目」「買い目の行」は狙い馬の買い目（南関東だけ。決めた方式の「買い目」とは別で、成績は results.py が別に数える）
        "単勝の狙い馬": None if aimed is None else {"馬番": aimed, "文": notice_text.aimed_lines(sheet), "買い目": [[bet[0], *map(int, bet[1:])] for bet in notice_text.aimed_bets(sheet)],
                                             "買い目の行": notice_text.aimed_card_lines(sheet)},
        "注意する人気馬": sheet.marked("消"), "注目の穴馬": sheet.marked("☆"),   # 通知の文の最後の2行と同じ馬（別の印になった馬も入る）
        "買い目": [[bet[0], *map(int, bet[1:])] for bet in made.bets], "根拠": list(made.reasons), "発売": sorted(material.sold),
        "馬": json.loads(sheet.horses.to_json(orient="records", force_ascii=False)),
        "複勝オッズ": {str(number): low for number, low in place_odds.lows(None if found is None else found.raw).items()},   # 低い方。全頭の表の「複勝の期待値」の列に使う（判断には使わない）
        "部品の記録": getattr(module, "NOTES", {}), "文": notice_text.text(sheet), "秒": round(time.perf_counter() - started, 1),
    }
    save(args.out, body)
    print(body["文"], flush=True)
    print(f"-- {target}・{made.kind}・{len(made.bets)} 点・{body['秒']} 秒", flush=True)
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
