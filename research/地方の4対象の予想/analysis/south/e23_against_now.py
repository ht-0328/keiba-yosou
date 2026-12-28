"""今の本番の方式との比べ: 同じレースで、本番を続ける案・決めた方式・改善の案を並べる。

    python e23_against_now.py            # 出力は south/data/seen/against-now.csv（過去の再現）・against-notices.csv（実際の通知）

(1) 過去の再現: 今の本番の決まり「荒れるレースで勝負」（11 頭以上・1〜3番人気の支持 70% 未満・買う馬らしさ 0.55 以上・戻りの見込み 1.0 以上で 10 点）を、前の研究の保存済みの表（発走 12 分前）に当てる。
    - 表は 2026-11-15 まで。「最後」はその日までの成績。
    - この決まりの線は、2024-07〜2026-11 の成績を見て選ばれている。だから再現の成績は高めに出る（決めた方式の「作る」「選ぶ」と同じ立場で、「最後」も本番には見た期間）。
    - 再現の表に無いレース（どれも少し）は、比べる全部の方式から外す。
(2) 実際の通知: 2026-11 月中旬からの記録。決まりは途中で変わった（2026-12-16 までは古い決まり、12-17 から今の決まり）ので、分けて数える。
    - 通知の記録が残っているのは、パソコンが動いていた日のレースだけ。記録の無い日も入れた同じ時期の全レースで、決めた方式と案を数えた行を参考に添える。
"""

from __future__ import annotations

import json
import sys

import pandas as pd
import setup

sys.path.insert(0, str(setup.HERE.parent / "audit"))

import a02_current_diag as past  # noqa: E402
import a07_current_method as notice  # noqa: E402

import common  # noqa: E402
import forms  # noqa: E402
import money  # noqa: E402
import outcomes  # noqa: E402
import rates  # noqa: E402
import seen  # noqa: E402
import settle as old  # noqa: E402

OFFSET, LAST_DAY, CHANGED = 12, "2026-11-15", "2026-12-17"
NOTICE = "実際の通知"
RULE = "今の本番の決まり（再現）"
PICKED = (forms.NOW, "単勝と枠連の両方が出たレースだけ", "単勝＋その馬の枠を含む枠連", "枠連の払戻と確率を直す", "単勝だけ")


def settled(bets: pd.DataFrame, book: money.Book) -> pd.DataFrame:
    """精算して、成績の部品（rates.stats_in）が読む形にする。運を除いた値は、単勝と枠連のほかには無いので付けない。"""
    done = money.settle(bets, book)
    return done.assign(back=done["payout"] / 100.0, mix=float("nan"), final=float("nan"))


def field_of(races: pd.DataFrame) -> old.Universe:
    return old.Universe(pd.DataFrame({"race_id": races["race_id"], "race_date": races["date"]}))


def replay(book: money.Book) -> list[dict]:
    """過去の再現と、同じレースでの決めた方式・案。"""
    horses, _, _ = past.load()
    races = rates.held()
    chosen = past.picks(horses[horses["race_id"].isin(set(races["race_id"]))], past.Rule())
    races = races[races["race_id"].isin(set(chosen.index)) & (races["date"] <= LAST_DAY)]
    table = outcomes.table(OFFSET)
    methods = {RULE: settled(past.tickets(chosen[chosen["battle"]]), book), **{name: forms.FORMS[name](table) for name in PICKED}}
    spans, out = {name: races[races["period"] == name] for name in seen.NAMES} | {"3期間の合計": races}, []
    for period, some in spans.items():
        out += [{"期間": period, "方式": name, **rates.stats_in(bets, field_of(some))} for name, bets in methods.items()]
    return out


def notices(book: money.Book) -> list[dict]:
    """実際の通知の買い目と、同じレースでの決めた方式・案（14 分前・12 分前）。"""
    known, bets = notice.collect()
    everything = rates.held()
    races = everything[everything["race_id"].isin(set(known.loc[known["kind"] == "地方", "race_id"]))]
    real = settled(bets[(bets["kind"] == "地方") & bets["race_id"].isin(set(races["race_id"]))].drop(columns="kind"), book)
    ours = {f"{name}（{offset}分前）": forms.FORMS[name](outcomes.table(offset)) for name in PICKED for offset in (14, 12)}
    methods, whole = {NOTICE: real} | ours, everything[everything["date"] >= races["date"].min()]
    spans = {"古い決まり（12-16 まで）": races[races["date"] < CHANGED], "今の決まり（12-17 から）": races[races["date"] >= CHANGED], "全部": races}
    out = [{"期間": period, "方式": name, **rates.stats_in(rows, field_of(some))} for period, some in spans.items() for name, rows in methods.items()]
    return out + [{"期間": "参考: 同じ時期の全レース（通知の記録が無い日も入れる）", "方式": name, **rates.stats_in(rows, field_of(whole))} for name, rows in ours.items()]


def rule_names() -> dict[str, int]:
    """通知の記録に書いてある決まりの名前ごとの、南関東のレースの数（決まりが変わった日を確かめる）。"""
    found: dict[str, int] = {}
    ids = set(rates.held()["race_id"])
    for path in sorted(notice.NOTIFY.glob("地方/2026-*/*.直前.json")):
        race = path.name.split(".")[0]
        if race in ids:
            key = f"{'12-17 から' if race[:8] >= CHANGED.replace('-', '') else '12-16 まで'}・{json.loads(path.read_text(encoding='utf-8')).get('決まり') or '決まりの名前なし'}"
            found[key] = found.get(key, 0) + 1
    return found


def main() -> None:
    common.lower_priority()
    book = money.Book.read()
    first, second = pd.DataFrame(replay(book)), pd.DataFrame(notices(book))
    first.to_csv(seen.FOLDER / "against-now.csv", index=False, encoding="utf-8-sig")
    second.to_csv(seen.FOLDER / "against-notices.csv", index=False, encoding="utf-8-sig")
    shown = ["期間", "方式", "レース", "対象", "購入率", "平均点数", "的中率", "回収率", "下", "上", "除5", "購入額", "純利益", "最大の落ち込み", "最大連敗"]
    print(first[shown].round(3).to_string())
    print(second[shown].round(3).to_string())
    print(rule_names())


if __name__ == "__main__":
    sys.exit(main())
