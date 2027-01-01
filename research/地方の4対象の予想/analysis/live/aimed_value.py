"""高知ファイナルと交流重賞の「単勝の狙い馬」の値（締め切りの見立ての期待値）を、発走前に作る。本番の部品（live_kochi.py・live_graded.py）が、判断と並べて、別のプロセスで動かす（aimed_run.py）。

    aimed_value.py <race_id> --target <対象> --at <届いていた発表の時刻（0 時からの分）> --buy <買う時刻（発走の何分前か）> --out <JSON>

別のプロセスにするのは、先生と材料の部品が南関東の本番の部品（live_south・south_materials）と同じもので、高知ファイナル・交流重賞の部品と同じ名前のファイルを読み込むため。
道すじは、確かめ（single/s02_table.py・s03_teacher.py）と同じ。
1. オッズを使わない材料と能力の予想（south_materials.build。全場の特徴量の表の、このレースの行）。
2. 買う時刻の市場の列（single/market_rows.py）。届いていた発表と、それより前の発表から作る。発走前に作れない列（drift_features.NOT_LIVE。馬連の列と、能力の予想の1つ）は空にする。
   前の時刻（3・6・16・46 分前）は、確かめの表の「14 分前から見た 17・20・30・60 分前」と同じ間隔になるように、買う時刻に合わせてずらす。
3. オッズの動きの予想（single/drift_model.py）。確かめの表（単勝の探索/<対象>/table-K14.parquet）の、その日より前の、その対象の行だけで1回学んで置く。
   発走前に作れない列は、学ぶときも空にする（発走前に作れる形と同じにする）。
4. 先生（live_south.raw_of。その年のモデル）を、締め切りの見立てのオッズに当てた勝つ確率。先生の形は、対象の決まり（close_value.RULES の teacher）のもの。
5. 締め切りの見立ての期待値（notice/close_value.py。その対象の決まりの確率・動きの条件を満たさない馬は空）。
出力の JSON: {"馬": [{"horse_no", "win", "p", "drift", "ev_close"}…], "記録": {…}}。作れなければ {"失敗": 理由}。
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import live_places  # noqa: E402

#: 確かめの表の、前の時刻の列（名前 → 発走の何分前の断面か）。買う時刻が 14 分前のときの値。
EARLIER = {"m_3": 17, "m_20": 20, "m_30": 30, "m_60": 60}
RACE_COLUMNS = ["venue", "race_no", "distance", "track", "going_dirt", "age_code"]
KEYS = ["race_id", "horse_no"]
#: 先生の形 → 平均するモデルの組（名前の頭）。both は、組ごとの平均（種の平均）を、さらに平均する（single/s03_teacher.py の p_both と同じ）。
TEACHERS = {"all": ("all",), "both": ("south", "all")}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("race_id")
    parser.add_argument("--target", required=True, help="対象（close_value.RULES に決まりのある、高知ファイナルか交流重賞）")
    parser.add_argument("--at", type=int, required=True, help="届いていた発表の時刻（開催日の 0 時からの分）。この時刻までの発表だけを見る")
    parser.add_argument("--buy", type=int, default=live_places.BUY_MINUTES, help="買う時刻（発走の何分前か）")
    parser.add_argument("--out", type=Path, required=True)
    return parser


def save(path: Path, body: dict) -> None:
    part = path.with_name(f"{path.name}.{os.getpid()}.part")          # 書きかけを読ませない
    part.write_text(json.dumps(body, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    os.replace(part, path)


def offsets(buy: int) -> dict[str, int]:
    """前の時刻の列 → 発走の何分前までの発表を見るか。買う時刻に合わせてずらす（14 分前の形なら、そのまま）。"""
    shift = live_places.MODEL_MINUTES - buy
    return {name: minutes - shift for name, minutes in EARLIER.items()}


def market_of(race, buy: int):
    """買う時刻の市場の列（1行 = 届いていた発表に単勝オッズのあった1頭）。発表が古すぎれば空。"""
    import base
    import market_rows
    import pandas as pd
    import raw_odds

    found = race.arrival
    now = pd.DataFrame({"race_id": [race.race_id], "minutes_before": [found.minutes_before + live_places.MODEL_MINUTES - buy], "raw": [found.raw]})
    wanted = offsets(buy)
    chosen = raw_odds.choose(list(found.records), race.post, tuple(sorted(set(wanted.values()))))
    earlier = {name: pd.DataFrame({"race_id": [race.race_id], "raw": [chosen[f"K{minutes}"][1]]} if f"K{minutes}" in chosen else {"race_id": [], "raw": []})
               for name, minutes in wanted.items()}
    entries = pd.read_parquet(base.DATA / "entries.parquet", filters=[("race_id", "==", race.race_id)]).drop_duplicates(KEYS).astype({"horse_no": int, "frame": int})
    table = market_rows.table(now, pd.DataFrame({"race_id": [], "minutes_before": [], "raw": []}), earlier, entries, live_places.MODEL_MINUTES)
    return table.merge(entries[[*KEYS, "frame", "sex", "age"]], on=KEYS, how="left")


def with_race(table, row, day: str, facts):
    """市場の列に、レースの列と、能力の予想（オッズを使わない）を足す。確かめの表（s02_table.build）と同じ列になる（発走前に作れない列は空）。"""
    import drift_features

    made = [name for name in drift_features.ABILITIES if name not in drift_features.NOT_LIVE]
    out = table.assign(date=day, **{name: row[name] for name in RACE_COLUMNS}).merge(facts[[*KEYS, *made]].astype({"horse_no": int}), on=KEYS, how="left")
    return out.assign(**{name: float("nan") for name in drift_features.NOT_LIVE})


def learned_rows(target: str, day: str):
    """オッズの動きを学ぶ行（確かめの表の、その日より前の、その対象の行。発走前に作れない列は空にする）。"""
    import drift_features
    import pandas as pd
    import places

    table = pd.read_parquet(places.ORIGINAL / "単勝の探索" / target / f"table-K{live_places.MODEL_MINUTES}.parquet")
    table = table[table["date"] < day].reset_index(drop=True)
    return drift_features.prepared(table.assign(**{name: float("nan") for name in drift_features.NOT_LIVE}))


def drift_booster(target: str, day: str):
    """（オッズの動きのモデル, 置いたファイルの名前）。学ぶ行の数が同じなら同じモデルなので、行の数を名前に入れて置き、あれば読むだけにする。"""
    import drift_model as learner
    import lightgbm as lgb
    import places

    rows = learned_rows(target, day)
    known = int(learner.label(rows).notna().sum())
    path = places.WORK / "live" / target / f"aimed-drift-K{live_places.MODEL_MINUTES}-{known}.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f"{path.name}.{os.getpid()}.part")
        part.write_text(learner.fit(rows).model_to_string(), encoding="utf-8", newline="\n")
        os.replace(part, path)
    return lgb.Booster(model_str=path.read_text(encoding="utf-8")), path.name


def shift_of(raw, form: str):
    """先生の「市場からのずれ」（その形の、組ごとの種の平均の、平均）。``raw`` は live_south.raw_of の表（列の名前は <組>-s<種>）。組のモデルが1つも無ければ止める。"""
    parts = []
    for group in TEACHERS[form]:
        names = [name for name in raw.columns if name.startswith(f"{group}-")]
        if not names:
            raise LookupError(f"先生のモデルがありません（{group}）")
        parts.append(raw[names].mean(axis=1).to_numpy(float))
    return sum(parts) / len(parts)


def chances_of(table, drift, facts, day: str, form: str):
    """（先生の勝つ確率, 使ったモデルの名前）。``table`` は市場の列、``drift`` はオッズの動きの予想、``form`` は先生の形。式は single/s03_teacher.py の p_all・p_both と同じ。"""
    import a21_softmax
    import live_south
    import numpy as np

    cats = facts["venue_cat"].dropna()
    deck = table[KEYS].assign(race_date=day, year=int(day[:4]), ran=True, win=table["win"], won=0.0, win_payout=0.0, venue_cat=cats.iloc[0] if len(cats) else np.nan)
    raw = live_south.raw_of(deck, table[KEYS].assign(drift_all=drift), facts.astype({"horse_no": int}))
    score = raw["lm"].to_numpy(float) + shift_of(raw, form)
    loaded = live_south.NOTES.get("先生のモデル", [name for name in raw.columns if name not in (*KEYS, "lm")])          # 年の入った名前（<組>-<年>-s<種>）
    used = [name for name in loaded if name.split("-")[0] in TEACHERS[form]]
    return raw[KEYS].assign(p=a21_softmax.group_softmax(score, a21_softmax.race_starts(raw["race_id"]))), used


def values(args: argparse.Namespace, day: str) -> dict:
    """馬ごとの値と、記録。"""
    import arrival
    import base
    import close_value
    import drift_features
    import pandas as pd
    import south_materials
    from live_race import LiveRace

    started = time.perf_counter()
    row = pd.read_parquet(base.DATA / "races.parquet", filters=[("race_id", "==", args.race_id)]).iloc[0]
    post = int(row["post_time"][:2]) * 60 + int(row["post_time"][2:])
    found = arrival.read(args.race_id, post, args.at)
    if found is None:
        return {"失敗": "オッズの発表が届いていない"}
    rule = close_value.RULES[args.target]
    race = LiveRace(args.race_id, day, args.target, post, found)
    with contextlib.redirect_stdout(sys.stderr):
        facts, abilities, earlier = south_materials.build(race)
        table = with_race(market_of(race, args.buy), row, day, facts)
        if table.empty:
            return {"失敗": f"届いている発表が古い（発走 {found.minutes_before} 分前の発表）"}
        model, name = drift_booster(args.target, day)
        table["drift"] = model.predict(drift_features.prepared(table)[drift_features.FEATURES])
        chance, teachers = chances_of(table, table["drift"], facts, day, rule.teacher)
    table = table.merge(chance, on=KEYS, how="left")
    table[close_value.COLUMN] = close_value.values(table["p"], table["win"], table["drift"], rule)
    horses = table[["horse_no", "win", "p", "drift", close_value.COLUMN]].astype({"horse_no": int})
    notes = {"対象": args.target, "先生の形": rule.teacher, "発表（発走の何分前）": found.minutes_before, "買う時刻（分前）": args.buy, "オッズの動きのモデル": name, "先生のモデル": teachers, "能力のモデル": abilities,
             "届いていた前のレースの結果": earlier, "秒": round(time.perf_counter() - started, 1)}
    return {"馬": json.loads(horses.to_json(orient="records")), "記録": notes}


def main() -> int:
    args = build_parser().parse_args()
    day = f"{args.race_id[:4]}-{args.race_id[4:6]}-{args.race_id[6:8]}"
    live_places.enter(live_places.next_day(day))
    try:
        live_places.must_be_live()
        import base
        import places

        places.open_copy(base.SOUTH)          # 先生と材料は、南関東の本番の部品（live_south）が読むものと同じ
        sys.path.append(str(live_places.ANALYSIS / "single"))          # 後ろに足す（同じ名前の places は、並行記録のものを使う）
        save(args.out, values(args, day))
        return 0
    except Exception as error:  # noqa: BLE001 — 失敗を記録に残して終わる（通知は、狙い馬なしで出る）
        import traceback

        traceback.print_exc()
        save(args.out, {"失敗": f"{type(error).__name__}: {error}"[:300]})
        return 1


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
