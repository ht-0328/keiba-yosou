"""その日の成績: 4対象の通知した買い目（発走前の判断の記録）を、元DB の払戻で精算する。発走前の通知が、その日の終わりと次の朝に別のプロセスとして動かす。

    results.py --day 2026-12-29 --out <成績の JSON>

- 読むのは、判断の記録（reports/発走前の通知/地方4対象/<開催日>/<race_id>.json。decide.py が書いたもの）と、元DB の払戻・返還（読み取り専用）。
- 精算は、研究と同じ部品（money.settle。返還・同じ枠の返還・特払・同着を、決まりどおりに扱う）。
- 書くのは、--out の JSON（結果待ちのレースの数・投稿する文・添付する表の場所）と、同じフォルダの <開催日>.csv（レースごとの精算）・成績.md（開催日ごと・対象ごとの表と通算）。
- 狙い馬の買い目（記録の「単勝の狙い馬」の「買い目」。南関東の単勝の狙い馬の単勝と複勝）は、決めた方式の買い目とは別に数える（aimed_results.py。精算は 狙い馬の買い目/<開催日>.csv）。
- 払戻のまだ届いていないレースは「結果待ち」に数え、成績には入れない（次に流したときに入る）。馬券は買っていない（通知した買い目を買ったとしたときの成績）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import live_places  # noqa: E402

RACE_COLUMNS = ["開催日", "race_id", "対象", "種類", "推奨度", "点数", "購入額", "返還額", "払戻額", "的中"]
CANCELLED = "9"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--day", required=True, help="開催日 YYYY-MM-DD")
    parser.add_argument("--out", type=Path, required=True, help="成績を書く JSON（同じフォルダに、レースごとの精算と通算の表も書く）")
    parser.add_argument("--records", type=Path, default=None, help="判断の記録の置き場（既定: reports/発走前の通知/地方4対象）")
    return parser


def read_records(folder: Path, targets: tuple[str, ...]) -> list[dict]:
    """その日の、4対象のレースの判断（通知の文までできたものだけ）。"""
    found = []
    for path in sorted(folder.glob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if record.get("対象") in targets and record.get("文") and not record.get("失敗") and not record.get("確かめ（過去のレース）"):
            found.append(record)
    return found


def percent(paid: float, stake: float) -> str:
    return "－" if not stake else f"{paid / stake:.0%}"


def line(title: str, rows) -> str:
    """「ばんえい: 12レース（買った 4・見送り 8）・9点 900円 → 払戻 1,230円・回収率 137%・的中 2レース」の形。"""
    bought = rows[rows["点数"] > 0]
    stake, paid = float(bought["購入額"].sum()), float(bought["払戻額"].sum())
    back = f"・返還 {int(bought['返還額'].sum()):,}円" if bought["返還額"].sum() else ""
    return (f"{title}: {len(rows)}レース（買った {len(bought)}・見送り {len(rows) - len(bought)}）・{int(bought['点数'].sum())}点 {int(stake):,}円 → "
            f"払戻 {int(paid):,}円・回収率 {percent(paid, stake)}・的中 {int(bought['的中'].sum())}レース{back}")


def main() -> int:
    args = build_parser().parse_args()
    live_places.enter(live_places.next_day(args.day))

    import duckdb
    import pandas as pd

    import aimed_results
    import b01_extract
    import base
    import money
    import today

    live_places.must_be_live()
    folder = args.records or base.PROJECT / "reports" / "発走前の通知" / "地方4対象"
    records = read_records(folder / args.day, base.TARGETS)
    bets = pd.DataFrame([(record["race_id"], *bet) for record in records for bet in record["買い目"]], columns=["race_id", "ticket", "a", "b", "c", "stake"])
    aimed = aimed_results.bets_of(records)

    con = duckdb.connect(str(base.NV_COPY), read_only=True)
    whole, b01_extract.WHERE = b01_extract.WHERE, today.only_day(args.day)
    try:
        con.execute("SET threads = 4")
        races, payouts, refunds, entries = b01_extract.races(con), b01_extract.payouts(con), b01_extract.refunds(con), b01_extract.entries(con)
    finally:
        b01_extract.WHERE = whole
        con.close()
    finished = set(payouts["race_id"]) | set(races.loc[races["stage"] == CANCELLED, "race_id"])
    waiting = sorted(({record["race_id"] for record in records if record["買い目"]} | set(aimed["race_id"])) - finished)
    done, aimed_done = bets[bets["race_id"].isin(finished)], aimed[aimed["race_id"].isin(finished)]
    sold = pd.concat([done, aimed_done])[["race_id", "ticket"]].drop_duplicates().assign(sold=1)          # 通知した買い目は、売っていた券種として精算する（払戻が無ければ、外れ）
    book = money.Book(payouts, money.with_frames(refunds, entries), sold)
    settled = money.settle(done, book) if len(done) else done.assign(paid=[], refunded_stake=[])
    aimed_rows = aimed_results.table(args.day, records, money.settle(aimed_done, book) if len(aimed_done) else aimed_done.assign(paid=[], refunded_stake=[]))
    by_race = settled.groupby("race_id").agg(points=("stake", "size"), stake=("stake", "sum"), back=("refunded_stake", "sum"), paid=("paid", "sum")) if len(settled) else pd.DataFrame(columns=["points", "stake", "back", "paid"])

    rows = []
    for record in records:
        race_id = record["race_id"]
        if race_id in waiting:
            continue
        got = by_race.loc[race_id] if race_id in by_race.index else {"points": 0, "stake": 0.0, "back": 0.0, "paid": 0.0}
        rows.append([args.day, race_id, record["対象"], record["種類"], record["推奨度"], int(got["points"]), float(got["stake"]), float(got["back"]), float(got["paid"]), int(got["paid"] > 0)])
    table = pd.DataFrame(rows, columns=RACE_COLUMNS)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out.with_suffix(".csv"), index=False, encoding="utf-8-sig")
    aimed_every = aimed_results.saved(args.out.parent / aimed_results.FOLDER, args.day, aimed_rows)

    every = pd.concat([pd.read_csv(path, dtype={"race_id": str}) for path in sorted(args.out.parent.glob("????-??-??.csv"))], ignore_index=True)
    every = every[every["開催日"] <= args.day]
    texts = [f"**{args.day} 地方4対象の通知の買い目の成績**（決めた方式。買ったとしたときの成績）"]
    if len(table):
        texts += [line("その日", table), *(f"- {line(target, table[table['対象'] == target])}" for target in base.TARGETS if (table["対象"] == target).any())]
    if len(every) and every["開催日"].nunique() > 1:
        texts += [line(f"{every['開催日'].min()} からの通算", every), *(f"- {line(target, every[every['対象'] == target])}" for target in base.TARGETS if (every["対象"] == target).any())]
    texts += aimed_results.texts(aimed_rows, aimed_every)
    if waiting:
        texts.append(f"その日の結果待ち: {len(waiting)} レース（まだ数えていない）")

    report = args.out.parent / "成績.md"
    lines = ["# 地方4対象の通知の買い目の成績（決めた方式）", "", "通知した買い目を、そのまま買ったとしたときの成績。払戻は元DB の確定の値。見送りのレースは、買ったレースに数えない。", ""]
    for day, part in every.groupby("開催日", sort=True):
        lines += [f"## {day}", "", line("合計", part), "", *(f"- {line(target, part[part['対象'] == target])}" for target in base.TARGETS if (part["対象"] == target).any()), ""]
    lines += ["## 通算", "", line("合計", every), "", *(f"- {line(target, every[every['対象'] == target])}" for target in base.TARGETS if (every["対象"] == target).any()), ""] if len(every) else []
    report.write_text("\n".join(lines + aimed_results.report(aimed_every)), encoding="utf-8", newline="\n")

    body = {"開催日": args.day, "レース": len(records), "結果待ち": len(waiting), "文": "\n".join(texts) if len(records) else "", "添付": str(report)}
    args.out.write_text(json.dumps(body, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(body["文"], flush=True)
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
