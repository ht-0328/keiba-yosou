"""発走前の通知の記録（直前.json）を、当時の印と買い目のまま、確定の着順と払戻に照らす（元DB は開かない）。

    uv run python "research/地方の予想の作り直し/analysis/a06_notify_audit.py" 2026-12-17 2026-12-26

- 予定のレース → 予想の記録 → 直前の買い目の記録 → 型（勝負・見送り・なし） → 投稿 の件数。
- 見送りの条件（頭数・1〜3番人気の支持・買う馬らしさ・戻りの見込み）の組み合わせごとの件数と、1つだけ外したときに増える数。
- 印ごとの勝率・連対率・3着以内率・単勝と複勝の回収率、人気順との比べ。
- 勝負のレースの買い目（10点）の精算。単勝・複勝以外の払戻は data/payouts.parquet があるときだけ。
- オッズの発表時刻が発走の何分前か。
出力は reports/地方の予想の作り直し/02-通知の記録の照合.md。
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
import settle  # noqa: E402

NOTIFY = common.PROJECT / "reports" / "発走前の通知"
MARKS = ("◎", "○", "▲", "△", "☆", "注", "消")
LINE = re.compile(r"^(\d\d:\d\d:\d\d) (\S+?) (\d+)R.*?（(\d\d):(\d\d) 発走）: (.*)$")
FIELD_MIN, SHARE_MAX, LIKENESS_MIN, PAYBACK_MIN = 11, 0.70, 0.55, 1.0


def scheduled(first: str, last: str) -> pd.DataFrame:
    facts = pd.read_parquet(common.FACTS, columns=["race_id", "race_date", "venue", "race_no", "horse_no", "abnormal", "ran", "finish", "popularity", "win_odds",
                                                    "win_payout", "place_payout"])
    facts["race_date"] = facts["race_date"].astype(str).str[:10]
    return facts[(facts["race_date"] >= first) & (facts["race_date"] <= last)].copy()


def log_events(first: str, last: str) -> pd.DataFrame:
    """進み具合の記録から、レースごとの発走時刻と、投稿したかどうか。"""
    rows = []
    for path in sorted((NOTIFY / "logs").glob("進み具合-地方-*.log")):
        day = path.stem[-10:]
        if not first <= day <= last:
            continue
        for text in path.read_text(encoding="utf-8", errors="replace").splitlines():
            found = LINE.match(text)
            if found:
                rows.append({"race_date": day, "venue": found[2], "race_no": int(found[3]), "post_min": int(found[4]) * 60 + int(found[5]), "event": found[6]})
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.groupby(["race_date", "venue", "race_no"]).agg(
        post_min=("post_min", "last"), posted=("event", lambda e: bool(e.str.contains("投稿しました").any())),
        failed=("event", lambda e: "／".join(sorted({x[:40] for x in e if ("失敗" in x or "できません" in x or "間に合" in x)})))).reset_index()


def records(first: str, last: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """直前の買い目の記録を、レースの表・馬の表・買い目の表にする。"""
    races, horses, bets = [], [], []
    for folder in sorted((NOTIFY / "地方").iterdir()):
        if not (folder.is_dir() and first <= folder.name <= last):
            continue
        for path in sorted(folder.glob("*.直前.json")):
            rid = path.name.split(".")[0]
            body = json.loads(path.read_text(encoding="utf-8"))
            entry = body.get("入力") or {}
            axis = (body.get("候補") or {}).get("購入軸") or {}
            announced = str(body.get("オッズの発表月日時分") or "")
            races.append({"race_id": rid, "kind": body.get("型"), "reason": body.get("理由") or "", "field": entry.get("頭数"), "share": body.get("1〜3番人気の支持"),
                          "likeness": axis.get("買う馬らしさ"), "payback": axis.get("戻りの見込み"), "axis": axis.get("馬番"),
                          "announced_min": int(announced[4:6]) * 60 + int(announced[6:8]) if len(announced) == 8 else np.nan,
                          "groups_bet": (body.get("モデルの組ごとの判断") or {}).get("勝負と見た組の数")})
            marks = {int(no): mark for no, mark in (body.get("印") or {}).items()}
            for horse in entry.get("馬") or []:
                horses.append({"race_id": rid, "horse_no": horse["馬番"], "mark": marks.get(horse["馬番"], ""), "odds_then": horse.get("単勝オッズ"), "pop_then": horse.get("人気"),
                               "p_win": horse.get("勝つ確率"), "p_top3": horse.get("3着以内の確率"), "likeness": horse.get("買う馬らしさ"), "payback": horse.get("戻りの見込み")})
            for buy in body.get("買う馬") or []:
                bets += tickets(rid, buy)
    return pd.DataFrame(races), pd.DataFrame(horses), pd.DataFrame(bets)


def tickets(rid: str, buy: dict) -> list[dict]:
    """記録の「買う馬」から、通知と同じ 10 点（単勝・馬単・3連単・ワイド・馬連・3連複）を作る。"""
    axis, others = buy["馬番"], list(buy.get("相手") or [])
    rows = [{"race_id": rid, "ticket": "単勝", "a": axis, "b": 0, "c": 0}]
    rows += [{"race_id": rid, "ticket": "馬単", "a": axis, "b": second, "c": 0} for second in buy.get("馬単の相手") or []]
    for second in buy.get("3連単の2着") or []:
        rows += [{"race_id": rid, "ticket": "3連単", "a": axis, "b": second, "c": third} for third in others if third != second]
    for partner in buy.get("ワイドと馬連の相手") or []:
        rows += [{"race_id": rid, "ticket": ticket, "a": axis, "b": partner, "c": 0} for ticket in ("ワイド", "馬連")]
        rows += [{"race_id": rid, "ticket": "3連複", "a": axis, "b": partner, "c": third} for third in others if third != partner]
    return [dict(row, stake=100) for row in rows]


def mark_table(horses: pd.DataFrame) -> str:
    rows = []
    groups = [(mark, horses[horses["mark"] == mark]) for mark in MARKS]
    groups += [(f"{n}番人気（確定）", horses[horses["popularity"] == n]) for n in (1, 2, 3)]
    groups += [("勝つ確率1位", horses[horses["rank_win"] == 1]), ("3着以内の確率1位", horses[horses["rank_top3"] == 1])]
    for name, part in groups:
        part = part[part["ran"]]
        if part.empty:
            continue
        rows.append([name, len(part), common.pct((part["finish"] == 1).mean()), common.pct((part["finish"] <= 2).mean()), common.pct((part["finish"] <= 3).mean()),
                     common.pct(part["win_payout"].sum() / (100 * len(part))), common.pct(part["place_payout"].sum() / (100 * len(part))),
                     f"{part['popularity'].mean():.1f}", f"{part['win_odds'].median():.1f}"])
    return common.table(["印・選び方", "頭数", "勝率", "連対率", "3着以内率", "単勝の回収率", "複勝の回収率", "平均の人気", "単勝オッズの中央"], rows)


def skip_table(races: pd.DataFrame) -> str:
    """見送りの条件の通り方（記録の値で数え直す）。"""
    part = races.dropna(subset=["field", "share", "likeness", "payback"])
    flags = {"11頭以上": part["field"] >= FIELD_MIN, "支持70%未満": part["share"] < SHARE_MAX, "買う馬らしさ0.55以上": part["likeness"] >= LIKENESS_MIN,
             "戻りの見込み1.0以上": part["payback"] >= PAYBACK_MIN}
    every = np.logical_and.reduce(list(flags.values()))
    rows = [[name, int(flag.sum()), common.pct(flag.mean()), int(np.logical_and.reduce([other for key, other in flags.items() if key != name]).sum() - every.sum())]
            for name, flag in flags.items()]
    rows.append(["4つとも", int(every.sum()), common.pct(every.mean()), "－"])
    combos = pd.DataFrame(flags).astype(int).astype(str).agg("".join, axis=1).value_counts().sort_index()
    lines = [common.table(["条件", "通ったレース", "割合", "この条件だけ外すと増える数"], rows), "",
             "条件の組み合わせ（頭数・支持・買う馬らしさ・戻りの見込みの順。1 = 通った）: " + "、".join(f"{key} が {value}" for key, value in combos.items())]
    return "\n".join(lines)


def main() -> None:
    common.lower_priority()
    first, last = sys.argv[1], sys.argv[2]
    facts = scheduled(first, last)
    races, horses, bets = records(first, last)
    events = log_events(first, last)
    plan = facts.drop_duplicates("race_id")[["race_id", "race_date", "venue", "race_no"]]
    plan = plan.merge(races, on="race_id", how="left").merge(events, on=["race_date", "venue", "race_no"], how="left")
    plan["forecast"] = [(NOTIFY / "地方" / day / f"{rid}.json").exists() for day, rid in zip(plan["race_date"], plan["race_id"])]
    plan["lead"] = plan["post_min"] - plan["announced_min"]

    out = [f"# 通知の記録の照合（{first}〜{last}）", "", "当時の記録（直前.json）の印と買い目を変えずに、確定の着順と払戻に照らした。", "",
           "## 1. 予定のレースから通知までの件数", ""]
    days = plan.groupby("race_date").agg(予定=("race_id", "size"), 予想の記録=("forecast", "sum"), 直前の記録=("kind", "count"),
                                         勝負=("kind", lambda k: int((k == "勝負").sum())), 見送り=("kind", lambda k: int((k == "見送り").sum())),
                                         なし=("kind", lambda k: int((k == "なし").sum())), 投稿=("posted", lambda p: int(p.fillna(False).sum()))).reset_index()
    total = ["計"] + [int(days[name].sum()) for name in days.columns[1:]]
    out += [common.table(list(days.columns), days.values.tolist() + [total]), "",
            f"- 予定のレースのうち、直前の記録が無いもの: {int(plan['kind'].isna().sum())} レース（競馬場ごと: "
            + "、".join(f"{venue} {count}" for venue, count in plan[plan['kind'].isna()].groupby('venue').size().items()) + "）",
            f"- 型が「なし」の理由: " + "／".join(sorted(set(plan.loc[plan['kind'] == 'なし', 'reason'].str[:80]))),
            f"- 記録のあるレースで、モデルの組のどれかが勝負と見たもの: {int((plan['groups_bet'] > 0).sum())} レース", ""]
    lead = plan["lead"].dropna()
    out += ["## 2. オッズの発表時刻は発走の何分前か", "",
            common.table(["レース", "中央", "最小", "10%点", "90%点", "最大", "15分より前の割合"],
                         [[len(lead), f"{lead.median():.0f}分", f"{lead.min():.0f}分", f"{lead.quantile(0.1):.0f}分", f"{lead.quantile(0.9):.0f}分", f"{lead.max():.0f}分",
                           common.pct((lead > 15).mean())]]), ""]
    out += ["## 3. 見送りの条件の通り方", "", skip_table(plan), ""]

    horses = horses.merge(facts[["race_id", "horse_no", "ran", "finish", "popularity", "win_odds", "win_payout", "place_payout", "abnormal"]], on=["race_id", "horse_no"], how="left")
    horses["ran"] = horses["ran"].fillna(False).astype(bool)
    for name in ("win_payout", "place_payout"):
        horses[name] = horses[name].fillna(0)
    horses["rank_win"] = horses.groupby("race_id")["p_win"].rank(ascending=False, method="first")
    horses["rank_top3"] = horses.groupby("race_id")["p_top3"].rank(ascending=False, method="first")
    out += ["## 4. 印ごとの成績", "", f"記録のある {horses['race_id'].nunique()} レース。回収率は確定の払戻（100円あたり）。", "", mark_table(horses), ""]
    top = horses[horses["mark"] == "◎"]
    out += ["◎ の、そのときの人気ごとの頭数: " + "、".join(f"{int(pop)}番人気 {count}" for pop, count in top.groupby("pop_then").size().items()), ""]
    moved = horses[(horses["odds_then"] > 0) & (horses["win_odds"] > 0)]
    out += [f"そのときの単勝オッズと確定の単勝オッズの |log比| の平均: {np.abs(np.log(moved['win_odds'] / moved['odds_then'])).mean():.3f}（◎ だけ: "
            f"{np.abs(np.log(top['win_odds'] / top['odds_then']).replace([np.inf, -np.inf], np.nan)).mean():.3f}、◎ の 確定÷そのとき の中央 "
            f"{(top['win_odds'] / top['odds_then']).median():.2f}）", ""]

    out += ["## 5. 勝負のレースの買い目", ""]
    payout_file = common.DATA / "payouts.parquet"
    if bets.empty:
        out += ["勝負のレースは無い。", ""]
    elif not payout_file.exists():
        win = bets[bets["ticket"] == "単勝"].merge(horses[["race_id", "horse_no", "finish", "win_payout", "popularity"]], left_on=["race_id", "a"], right_on=["race_id", "horse_no"])
        out += [f"勝負 {bets['race_id'].nunique()} レース・{len(bets)} 点。単勝・複勝以外の払戻は、元DB の写しから取り出したあとに照らす。", "",
                common.table(["レース", "◎", "◎ の着順", "◎ の確定の人気", "単勝の払戻"], [[row.race_id, row.a, row.finish, row.popularity, row.win_payout] for row in win.itertuples()]), ""]
    else:
        payouts = pd.read_parquet(payout_file)
        refund_file = common.DATA / "refunds.parquet"
        refunds = pd.read_parquet(refund_file) if refund_file.exists() else None
        done = settle.settle(bets, payouts, refunds)
        rows = [[ticket, len(part), int((part["paid"] > 0).sum()), int(part["stake"].sum() - part["refunded_stake"].sum()), int(part["paid"].sum()),
                 common.pct(part["paid"].sum() / max(1, part["stake"].sum() - part["refunded_stake"].sum()))] for ticket, part in done.groupby("ticket", sort=False)]
        rows.append(["計", len(done), int((done["paid"] > 0).sum()), int(done["stake"].sum() - done["refunded_stake"].sum()), int(done["paid"].sum()),
                     common.pct(done["paid"].sum() / max(1, done["stake"].sum() - done["refunded_stake"].sum()))])
        out += [f"勝負 {bets['race_id'].nunique()} レース・{len(bets)} 点。", "", common.table(["券種", "点数", "的中", "購入額", "払戻", "回収率"], rows), ""]
        axis = bets[bets["ticket"] == "単勝"].merge(horses[["race_id", "horse_no", "finish", "popularity"]], left_on=["race_id", "a"], right_on=["race_id", "horse_no"])
        out += [common.table(["レース", "◎", "◎ の着順", "◎ の確定の人気"], [[row.race_id, row.a, row.finish, row.popularity] for row in axis.itertuples()]), ""]
    target = common.REPORTS / "02-通知の記録の照合.md"
    target.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
