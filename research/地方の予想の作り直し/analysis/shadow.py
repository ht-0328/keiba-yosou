"""並行記録: 本番の通知に手を入れずに、新しい方式の印と買い目を1日ぶん記録して、精算する（馬券は買わない・投稿もしない）。

    uv run python "research/地方の予想の作り直し/analysis/shadow.py" 2026-12-26          # その日の分を記録する
    uv run python "research/地方の予想の作り直し/analysis/shadow.py" --summary           # 貯めた記録から、成績の表だけ作り直す

使うのは、通知が残したものと、この研究が保存したモデルだけ（元DB は開かない・通知の設定も自動購入も変えない）。
- その日の時系列オッズ（reports/発走前の通知/地方/<日>/時系列オッズ.duckdb）。買う時刻（発走 12 分前）までに発表された断面だけを使う。
- 発走時刻（通知の進み具合ログの「（HH:MM 発走）」）。
- 事実表の写し（その日の結果が入った、翌朝以後のもの）。オッズを使わない材料と、結果・単勝と複勝の払戻に使う。
- 保存したモデル（a03 --final と a09 --final。data/models/<学びの締め日>/）。その日より前のレースだけで学んだものを使う。
  その日が学びに入っているモデルしか無いときは記録しない（--allow-seen を付けると、確かめ用として記録する。成績の表には入れない）。
印・買い目・精算は、過去の確かめ（a14・a16・settle）と同じ関数を使う。
単勝と複勝は事実表の払戻で精算する。馬単・ワイドは、払戻の表（a04 の出力）にそのレースが入ったあとで --summary を流すと精算される。
出力は reports/地方の予想の作り直し/並行記録/<日>.json と、同じ場所の 成績.md。
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import a01_features  # noqa: E402
import a05_snapshots  # noqa: E402
import a08_deck  # noqa: E402
import a14_marks  # noqa: E402
import a16_strategies  # noqa: E402
import common  # noqa: E402
import settle  # noqa: E402

OFFSET = 12
NOTIFY = common.PROJECT / "reports" / "発走前の通知"
OUT = common.REPORTS / "並行記録"
MODELS = common.DATA / "models"
TARGETS = ("won", "top2", "top3", "drift")
#: 事実表の払戻だけで精算できる券種。
FROM_FACTS = ("単勝", "複勝")
POST_LINE = re.compile(r"^\d\d:\d\d:\d\d (\S+) (\d+)R.*?（(\d\d):(\d\d) 発走）")
ODDS_SQL = """
SELECT DISTINCT h."開催年" || h."開催月日" || h."競馬場コード" || h."レース番号" AS key, h."データ区分" AS kubun, h."発表月日時分" AS announced,
       TRY_CAST(h."単勝票数合計" AS BIGINT) AS win_total, TRY_CAST(w."馬番" AS INTEGER) AS horse_no,
       TRY_CAST(w."オッズ" AS DOUBLE) / 10 AS win, TRY_CAST(p."最低オッズ" AS DOUBLE) / 10 AS plo, TRY_CAST(p."最高オッズ" AS DOUBLE) / 10 AS phi
FROM o1 h
JOIN "o1__単勝オッズ" w USING ("開催年", "開催月日", "競馬場コード", "開催回[第N回]", "開催日目[N日目]", "レース番号", "発表月日時分")
LEFT JOIN "o1__複勝オッズ" p USING ("開催年", "開催月日", "競馬場コード", "開催回[第N回]", "開催日目[N日目]", "レース番号", "発表月日時分", "馬番")
ORDER BY key, announced, horse_no
"""


def day_odds(day: str) -> pd.DataFrame:
    """通知が残したその日の時系列オッズを、a05 が読む形（1行 = 1つの断面の1頭）にする。"""
    import duckdb

    path = NOTIFY / "地方" / day / "時系列オッズ.duckdb"
    if not path.exists():
        raise SystemExit(f"{day} の時系列オッズがありません（通知が動かなかった日）: {path}")
    con = duckdb.connect(str(path), read_only=True)
    try:
        table = con.execute(ODDS_SQL).df()
    finally:
        con.close()
    return table.dropna(subset=["horse_no", "win"]).astype({"horse_no": "int64"})


def post_times(day: str, venue_codes: dict[str, str]) -> pd.DataFrame:
    """通知の進み具合ログから、レースごとの発走時刻（k・post = 0 時からの分）。同じレースが何度も出るので、最後の行を取る。"""
    path = NOTIFY / "logs" / f"進み具合-地方-{day}.log"
    if not path.exists():
        raise SystemExit(f"{day} の通知の進み具合ログがありません: {path}")
    found: dict[int, int] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = POST_LINE.match(line)
        if match and match.group(1) in venue_codes:
            key = int(f"{day.replace('-', '')}{venue_codes[match.group(1)]}{int(match.group(2)):02d}")
            found[key] = int(match.group(3)) * 60 + int(match.group(4))
    return pd.DataFrame({"k": list(found), "post": list(found.values())}, dtype="int64")


def newest_facts() -> Path:
    paths = sorted((NOTIFY / "事実表の写し").glob("nvdata-*.parquet"))
    if not paths:
        raise SystemExit("事実表の写しがありません")
    return paths[-1]


def model_folder(day: str, allow_seen: bool) -> tuple[Path, bool]:
    """その日より前のレースだけで学んだモデルのうち、いちばん新しいもの。無ければ、``allow_seen`` のときだけ、いちばん新しいもの（学びに入っている日）。"""
    folders = sorted(folder for folder in MODELS.iterdir() if folder.is_dir() and (folder / f"stage2-K{OFFSET}.json").exists()) if MODELS.exists() else []
    fresh = [folder for folder in folders if folder.name <= day]
    if fresh:
        return fresh[-1], False
    if folders and allow_seen:
        return folders[-1], True
    raise SystemExit(f"{day} より前のレースだけで学んだモデルがありません（a03 --final と a09 --final で保存する）")


def booster(path: Path):
    import lightgbm as lgb

    return lgb.Booster(model_str=path.read_text(encoding="utf-8"))


def day_deck(day: str, facts: Path, folder: Path) -> pd.DataFrame:
    """その日の買う時刻の表に、能力の予想と2段目の予想を付けたもの。"""
    features = a01_features.build(facts)
    features["race_date"] = features["race_date"].astype(str).str[:10]
    today = features[features["race_date"] == day].copy()
    if today.empty:
        raise SystemExit(f"事実表の写し {facts.name} に {day} のレースがありません（翌朝以後の写しを使う）")
    venue_codes = dict(features.drop_duplicates("venue")[["venue", "venue_code"]].astype(str).itertuples(index=False))
    for path in sorted(folder.glob("ability-*.txt")):
        family = path.stem.split("-", 1)[1]
        names = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["features"]
        today[f"a_{family}"] = booster(path).predict(today[names])
    keep = a08_deck.BASE + [name for name in a08_deck.CONTEXT if name in today.columns] + [name for name in today.columns if name.startswith("a_")]
    snap = a05_snapshots.build(a05_snapshots.with_times(day_odds(day)), post_times(day, venue_codes), (OFFSET,))[OFFSET]
    deck = a08_deck.build(snap, today[keep])
    deck["venue_cat"] = deck["venue_cat"].astype("float32")
    names = json.loads((folder / f"stage2-K{OFFSET}.json").read_text(encoding="utf-8"))["features"]
    missing = [name for name in names if name not in deck.columns]
    if missing:
        raise SystemExit(f"2段目のモデルの材料が表にありません: {missing}")
    for target in TARGETS:
        deck[f"{target}_full"] = booster(folder / f"stage2-K{OFFSET}-{target}.txt").predict(deck[names])
    return deck


def plans(deck: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """買い方ごとの買い目（過去の確かめと同じ関数・同じ線）。"""
    sets = {name: a16_strategies.plan_bets(deck, plan) for name, plan in a16_strategies.PLANS.items()}
    sets["E 切り替え型"] = a16_strategies.switching_bets(deck)
    return sets


def fact_payouts(deck: pd.DataFrame) -> pd.DataFrame:
    """事実表の単勝と複勝の払戻を、精算の部品が読む形にする。"""
    parts = []
    for ticket, column in (("単勝", "win_payout"), ("複勝", "place_payout")):
        hit = deck[deck[column].fillna(0) > 0]
        parts.append(pd.DataFrame({"race_id": hit["race_id"].astype(str), "ticket": ticket, "a": hit["horse_no"].astype(int), "b": 0, "c": 0, "payout": hit[column].astype(float)}))
    return pd.concat(parts, ignore_index=True)


def other_payouts(races: set[str]) -> pd.DataFrame:
    """払戻の表（a04 の出力）のうち、その日のレースの、単勝と複勝のほかの券種。まだ入っていなければ空。"""
    path = common.DATA / "payouts.parquet"
    if not path.exists():
        return pd.DataFrame(columns=[*settle.KEYS, "payout"])
    table = pd.read_parquet(path, filters=[("race_id", "in", sorted(races))])
    return table[~table["ticket"].isin(FROM_FACTS)]


def settle_day(sets: dict[str, pd.DataFrame], deck: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """買い方ごとに精算する。払戻の表にまだ無いレースの馬単・ワイドは ``open``（未精算）にして、成績に数えない。"""
    others = other_payouts(set(deck["race_id"].astype(str)))
    pay = pd.concat([fact_payouts(deck), others], ignore_index=True)
    known = set(others["race_id"].astype(str))
    gone = deck.loc[~deck["ran"], ["race_id", "horse_no"]]
    out = {}
    for name, bets in sets.items():
        done = settle.settle(bets, pay, gone)
        done["open"] = ~done["ticket"].isin(FROM_FACTS) & ~done["race_id"].isin(known)
        out[name] = done
    return out


def totals(done: pd.DataFrame) -> dict[str, float]:
    closed = done[~done["open"] & ~done["refunded"]]
    hit = closed[closed["paid"] > 0]
    return {"レース": int(closed["race_id"].nunique()), "点数": int(len(closed)), "購入額": float(closed["stake"].sum()), "払戻額": float(closed["paid"].sum()),
            "的中したレース": int(hit["race_id"].nunique()), "返還の点数": int(done["refunded"].sum()), "未精算の点数": int(done["open"].sum())}


def record(day: str, deck: pd.DataFrame, settled: dict[str, pd.DataFrame], folder: Path, seen: bool) -> dict[str, object]:
    marked = a14_marks.role_marks(deck)
    races = []
    for race_id, group in marked.groupby("race_id", sort=True):
        horses = [{"馬番": int(row.horse_no), "印": row.mark, "勝つ確率": round(float(row.pw), 4), "3着以内の確率": round(float(row.p3), 4), "単勝オッズ": float(row.win),
                   "人気": int(row.m_rank), "期待値": round(float(row.ev), 3), "出走": bool(row.ran), "着順": None if pd.isna(row.finish) else int(row.finish)}
                  for row in group.sort_values("horse_no").itertuples()]
        bets = {name: [{"券種": row.ticket, "組": [int(no) for no in (row.a, row.b, row.c) if no], "払戻": float(row.paid), "返還": bool(row.refunded), "未精算": bool(row.open)}
                       for row in done[done["race_id"] == race_id].itertuples()] for name, done in settled.items()}
        first = group.iloc[0]
        races.append({"race_id": race_id, "競馬場": first["venue"], "レース番号": int(race_id[-2:]), "頭数": int(first["m_field"]), "断面の古さ（発走からの分）": float(first["age"]),
                      "馬": horses, "買い目": {name: rows for name, rows in bets.items() if rows}})
    return {"開催日": day, "作った時刻": f"{datetime.now():%Y-%m-%d %H:%M:%S}", "買う時刻（発走の何分前）": OFFSET, "モデルの学びの締め日": folder.name, "学びに入っている日（確かめ用）": seen,
            "レースの数": len(races), "成績": {name: totals(done) for name, done in settled.items()}, "レース": races}


def summarize() -> None:
    """貯めた記録を全部読んで、買い方ごと・開催日ごとの成績の表を書く（確かめ用の日は入れない）。"""
    rows, total = [], {}
    for path in sorted(OUT.glob("20??-??-??.json")):
        day = json.loads(path.read_text(encoding="utf-8"))
        if day["学びに入っている日（確かめ用）"]:
            continue
        for name, one in day["成績"].items():
            rows.append([day["開催日"], name, day["レースの数"], one["レース"], one["点数"], one["的中したレース"], f"{one['購入額']:,.0f}", f"{one['払戻額']:,.0f}",
                         common.pct(one["払戻額"] / one["購入額"]) if one["購入額"] else "－", one["未精算の点数"]])
            sums = total.setdefault(name, {"日": 0, "対象": 0, "レース": 0, "点数": 0, "的中したレース": 0, "購入額": 0.0, "払戻額": 0.0, "未精算の点数": 0})
            sums["日"] += 1
            sums["対象"] += day["レースの数"]
            for key in ("レース", "点数", "的中したレース", "購入額", "払戻額", "未精算の点数"):
                sums[key] += one[key]
    head = [[name, one["日"], one["対象"], one["レース"], common.pct(one["レース"] / one["対象"]) if one["対象"] else "－", one["点数"],
             common.pct(one["的中したレース"] / one["レース"]) if one["レース"] else "－", f"{one['購入額']:,.0f}", f"{one['払戻額']:,.0f}",
             common.pct(one["払戻額"] / one["購入額"]) if one["購入額"] else "－", one["未精算の点数"]] for name, one in total.items()]
    out = ["# 並行記録の成績", "", "本番の通知と並べて、新しい方式の買い目を記録だけしたもの（馬券は買っていない）。1点 100 円・払戻は確定の値・返還は買った額から除く。",
           "日数が少ないうちは、回収率の良し悪しを言えない（1〜3年の単位で見る）。", "", "## 買い方ごとの累計", "",
           common.table(["買い方", "開催日", "対象のレース", "買ったレース", "購入率", "点数", "レースの的中率", "購入額", "払戻額", "回収率", "未精算の点数"], head), "",
           "## 開催日ごと", "", common.table(["開催日", "買い方", "対象のレース", "買ったレース", "点数", "的中したレース", "購入額", "払戻額", "回収率", "未精算の点数"], rows), ""]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "成績.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out[5:8]))


def resettle() -> None:
    """未精算の買い目が残っている日を、払戻の表で精算し直す（印と買い目は変えない）。"""
    for path in sorted(OUT.glob("20??-??-??.json")):
        day = json.loads(path.read_text(encoding="utf-8"))
        if not any(one["未精算の点数"] for one in day["成績"].values()):
            continue
        others = other_payouts({race["race_id"] for race in day["レース"]})
        paid = {(row.race_id, row.ticket, row.a, row.b, row.c): float(row.payout) for row in others.itertuples()}
        known = set(others["race_id"].astype(str))
        for race in day["レース"]:
            if race["race_id"] not in known:
                continue
            for bets in race["買い目"].values():
                for bet in bets:
                    if not bet["未精算"]:
                        continue
                    nos = sorted(bet["組"]) if bet["券種"] in settle.UNORDERED else list(bet["組"])
                    bet["払戻"] = paid.get((race["race_id"], bet["券種"], *nos, *[0] * (3 - len(nos))), 0.0)
                    bet["未精算"] = False
        for name in day["成績"]:
            bets = [(race["race_id"], bet) for race in day["レース"] for bet in race["買い目"].get(name, []) if not bet["返還"] and not bet["未精算"]]
            day["成績"][name].update({"レース": len({race for race, _ in bets}), "点数": len(bets), "購入額": 100.0 * len(bets), "払戻額": sum(bet["払戻"] for _, bet in bets),
                                     "的中したレース": len({race for race, bet in bets if bet["払戻"] > 0}),
                                     "未精算の点数": sum(bet["未精算"] for race in day["レース"] for bet in race["買い目"].get(name, []))})
        path.write_text(json.dumps(day, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")


def main() -> None:
    common.lower_priority()
    args = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
    if "--summary" in sys.argv:
        resettle()
        summarize()
        return
    day = args[0]
    facts = Path(args[1]) if len(args) > 1 else newest_facts()
    folder, seen = model_folder(day, "--allow-seen" in sys.argv)
    deck = day_deck(day, facts, folder)
    deck = a14_marks.prepare(a16_strategies.prepare(deck, ("full",)), "full")
    settled = settle_day(plans(deck), deck)
    for name, done in settled.items():
        done["open"] = done["open"].astype(bool)
    OUT.mkdir(parents=True, exist_ok=True)
    result = record(day, deck, settled, folder, seen)
    (OUT / f"{day}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(f"{day}: {result['レースの数']} レースを記録（モデルの学びの締め日 {folder.name}{'・確かめ用' if seen else ''}）")
    summarize()


if __name__ == "__main__":
    main()
