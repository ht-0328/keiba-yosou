"""1レース 1,000 円の組み合わせの買い目を、前もって決めた 6 つだけ比べる（続きの研究の 3）。

    python c19_sets.py 作る          # 「作る」だけを数えて、決まりどおりに 1 つ選ぶ（選んだ名前を data/sets-chosen.json に残す）
    python c19_sets.py 選ぶ          # 選んだ 1 つだけの「選ぶ」を 1 回読む

6 つの中身と決め方は docs/交流重賞の続きの研究-先に決めたこと.md。◎ は、c16 の判定で3着以内の確率が「良くなった」ときだけ、その確率で選び直す（data/signals-adopted.json）。
出力は graded/16-千円の組み合わせ-<期間>.md と 試した方式.csv。
"""

from __future__ import annotations

import json
import sys

import pandas as pd

import g_common as g
from g_common import base, common

import money
import odds
import report
from c09_catalog import settled_board

BUDGET = 1000
ROUGH, MIDDLE = 0.303, (4, 5)
STRONG, CLOSE = 1.5, 2.5
CHANCE, POINTS = 0.08, 5
LINES = json.loads((g.DATA / "sets-lines.json").read_text(encoding="utf-8"))          # 成績の実値なので、線は reports/ に置く
MINIMUM, KEPT = LINES["MINIMUM"], LINES["KEPT"]
CHOSEN = g.DATA / "sets-chosen.json"
Bet = tuple[str, int, int, int, int]


class Race:
    """1レースの、買う時刻に見えている組の表と ◎。"""

    def __init__(self, table: pd.DataFrame, head: int) -> None:
        self.table, self.head = table, head
        self.win = table[table["ticket"] == "単勝"].sort_values(["pm", "a"], ascending=[False, True])
        self.mates = [int(number) for number in self.win["a"] if number != head]
        self.favorite = float(self.win["price"].min())
        self.outsiders = float(self.win["pm"].iloc[3:].sum() / self.win["pm"].sum())

    def place(self, stake: int) -> Bet:
        return ("複勝", self.head, 0, 0, stake)

    def pairs(self, ticket: str, count: int, stake: int) -> list[Bet]:
        """◎ と相手の上から ``count`` 頭。馬単は ◎ が1着。"""
        if ticket not in set(self.table["ticket"]):
            return []
        return [(ticket, *((self.head, mate) if ticket == "馬単" else sorted((self.head, mate))), 0, stake) for mate in self.mates[:count]]

    def best(self, rows: pd.DataFrame, column: str, count: int) -> list[Bet]:
        rows = rows.sort_values([column, "ticket", "a", "b", "c"], ascending=[False, True, True, True, True]).head(count)
        return [(row.ticket, int(row.a), int(row.b), int(row.c), 100) for row in rows.itertuples()]

    def trios(self) -> list[Bet]:
        rows = self.table[self.table["ticket"] == "3連複"]
        return self.best(rows[(rows[["a", "b", "c"]] == self.head).any(axis=1)], "pm", 4)

    def trifectas(self) -> list[Bet]:
        return self.best(self.table[self.table["ticket"] == "3連単"], "pm", 6)

    def values(self) -> list[Bet]:
        return self.best(self.table[self.table["ticket"].isin(["馬連", "ワイド", "3連複"]) & (self.table["pm"] >= CHANCE)], "ev_market", POINTS)

    def outsider_wins(self) -> list[Bet]:
        return [("単勝", int(number), 0, 0, BUDGET // 2) for number in self.win["a"].iloc[MIDDLE[0] - 1:MIDDLE[1]]]


def by_shape(race: Race) -> list[Bet]:
    if race.favorite <= STRONG:
        return race.pairs("馬単", 3, 200)
    return race.pairs("ワイド", 3, 200) if race.favorite >= CLOSE else race.trios()


#: 名前 → 複勝 ◎ のほかに買うもの。残りのお金は、いつも複勝 ◎ に入れる。
SETS = {"ア 複勝＋馬連": lambda race: race.pairs("馬連", 2, 200), "イ 荒れやすいレースは4〜5番人気の単勝": lambda race: race.outsider_wins() if race.outsiders >= ROUGH else [], "ウ 複勝＋3連複": Race.trios, "エ 複勝＋3連単": Race.trifectas,
        "オ 形で替える": by_shape, "カ 期待値で選ぶ": Race.values}
BASE = "いまの形（複勝1点）"
PLAIN = "複勝1点（合わせた確率）"


def filled(race: Race, others: list[Bet]) -> list[Bet]:
    rest = BUDGET - sum(bet[4] for bet in others)
    return others + ([race.place(rest)] if rest else [])


def heads(period: str, moment: str, joined: bool) -> pd.Series:
    """レース → ◎ の馬番。``joined`` なら、売れ方を合わせた3着以内の確率で選び直す。"""
    now = pd.read_parquet(base.DATA / f"bets-{base.GRADED}-{period}-K{moment}.parquet").set_index("race_id")["a"]
    path = g.DATA / "signals-adopted.json"
    stage = json.loads(path.read_text(encoding="utf-8"))["3着以内"] if path.exists() else None
    if not (joined and stage):
        return now
    table = pd.read_parquet(g.DATA / f"signals-{moment}.parquet")
    table = table[table["race_id"].isin(now.index) & (table["low"] > 0)]
    table = table.assign(p=table[f"place_{stage}"], value=table[f"place_{stage}"] * table["low"])
    sure = table[table["p"] >= 0.5].sort_values(["race_id", "value", "horse_no"], ascending=[True, False, True]).drop_duplicates("race_id")
    best = table.sort_values(["race_id", "p", "horse_no"], ascending=[True, False, True]).drop_duplicates("race_id")
    fresh = pd.concat([sure, best[~best["race_id"].isin(set(sure["race_id"]))]]).set_index("race_id")["horse_no"]
    return fresh.combine_first(now).astype(int)


def races_of(period: str, moment: str, joined: bool) -> dict[str, Race | int]:
    """オッズの無い・古いレースは、◎ の馬番だけ。"""
    done, picked = settled_board(moment), heads(period, moment, joined)
    table = done[["race_id", "ticket", "a", "b", "c", "pm", "price"]].merge(odds.live_quinella(base.GRADED, period, int(moment)).assign(ticket="馬連", c=0).rename(columns={"odds": "seen"}), on=["race_id", "ticket", "a", "b", "c"], how="left")
    table["price"] = table["seen"].fillna(table["price"])
    table["ev_market"] = table["pm"] * table["price"]
    boards = dict(tuple(table[table["race_id"].isin(picked.index)].groupby("race_id")))
    return {race: Race(boards[race], int(head)) if race in boards else int(head) for race, head in picked.items()}


def bets_of(name: str, races: dict[str, Race | int]) -> pd.DataFrame:
    rows = []
    for race_id, race in races.items():
        bets = [("複勝", race, 0, 0, BUDGET)] if isinstance(race, int) else filled(race, SETS[name](race) if name in SETS else [])
        rows += [(race_id, *bet) for bet in bets]
    return pd.DataFrame(rows, columns=["race_id", "ticket", "a", "b", "c", "stake"])


def paired(mine: report.Result, now: report.Result) -> str:
    """いまの形との、レースごとの損益の差から出した回収率の差と 95% の幅。"""
    a, b = [one.settled.groupby("race_id")["paid"].sum() - one.settled.groupby("race_id")["stake"].sum() for one in (mine, now)]
    low, high = g.boot_rate((a - b).reindex(a.index).fillna(0).to_numpy(), pd.Series(BUDGET, index=a.index).to_numpy())
    return f"{(a - b).mean() / BUDGET * 100:+.1f}（{low * 100:+.0f}〜{high * 100:+.0f}）"


def record(results: dict[tuple[str, str], report.Result], period: str) -> None:
    """試した方式.csv に、数えた分を足す（同じ期間・時刻・形の前の行は消す）。"""
    path = g.OUT / "試した方式.csv"
    table, rows = pd.read_csv(path), []
    for (moment, name), one in results.items():
        v = one.values
        rows.append({"時刻": f"K{moment}", "予想": "続きの研究・1,000円", "形": f"{name}・{period}", f"{period}レース": v["購入レース"], f"{period}点数": v["平均点数"], f"{period}的中": v["レースの的中率"], f"{period}回収": v["回収率"], f"{period}下": v["95%の幅の下"],
                     f"{period}上": v["95%の幅の上"], f"{period}上位5除く": v["払戻の上位5件を除いた回収率"], "ひとこと": "比べる相手" if name == BASE else "数える前に決めた形"})
    fresh = pd.DataFrame(rows)
    old = table[~((table["予想"] == "続きの研究・1,000円") & table["形"].isin(fresh["形"]))]
    pd.concat([old, fresh], ignore_index=True).to_csv(path, index=False, encoding="utf-8-sig")


def main() -> None:
    common.lower_priority()
    period, book = sys.argv[1], money.Book.read()
    names = [PLAIN, *SETS] if period == "作る" else [json.loads(CHOSEN.read_text(encoding="utf-8"))["形"]]
    if names == [None]:
        print("残った形が無いので、「選ぶ」は読まない")
        return
    results, table = {}, []
    for moment in ("14", "12"):
        races = {joined: races_of(period, moment, joined) for joined in (False, True)}
        for name in (BASE, *names):
            one = results[(moment, name)] = report.evaluate(f"K{moment} {name}", odds.races(base.GRADED, period), bets_of(name, races[name != BASE]), book)
            v = one.values
            table.append([f"K{moment}", name, int(v["購入レース"]), f"{v['平均点数']:.1f}", common.pct(v["レースの的中率"]), common.pct(v["回収率"]), f"{v['95%の幅の下'] * 100:.0f}〜{v['95%の幅の上'] * 100:.0f}", common.pct(v["払戻の上位5件を除いた回収率"]), f"{v['的中の払戻の中央']:,.0f}",
                          int(v["最大連敗"]), f"{v['純利益']:+,.0f}", f"{v['最大の落ち込み']:,.0f}", "" if name == BASE else paired(one, results[(moment, BASE)])])
    lines = [f"# 1レース 1,000 円の組み合わせ: {period}", "", common.table(["時刻", "形", "レース", "点数", "的中率", "回収率", "幅", "上位5件除く", "当たりの払戻の中央（円）", "最大連敗", "損益（円）", "最大の落ち込み（円）", "いまの形との差（ポイント）"], table), ""]
    if period == "作る":
        left = {name: results[("14", name)].values for name in names if all(results[("14", name)].values[key] > line for key, line in MINIMUM.items())}
        best = max(left, key=lambda name: left[name]["払戻の上位5件を除いた回収率"], default=None)
        CHOSEN.write_text(json.dumps({"残った形": list(left), "形": best}, ensure_ascii=False), encoding="utf-8", newline="\n")
        lines.append(f"- 決まり（14 分前で、回収率 {common.pct(MINIMUM['回収率'])} 超・上位5件除き {common.pct(MINIMUM['払戻の上位5件を除いた回収率'])} 超）に残った形: {'、'.join(left) if left else 'なし'}。選んだ形: {best or 'なし（いまの形のまま）'}")
    else:
        v = results[("14", names[0])].values
        lines.append(f"- 決まり（14 分前で、回収率 {common.pct(KEPT['回収率'])} 以上・上位5件除き {common.pct(KEPT['払戻の上位5件を除いた回収率'])} 以上）: {'届いた' if all(v[key] >= line for key, line in KEPT.items()) else '届かない（いまの形のまま）'}")
    record(results, period)
    g.write(g.OUT / f"16-千円の組み合わせ-{period}.md", lines + ["", report.markdown([results[("14", name)] for name in (BASE, *names)], detail=False)])
    print("\n".join(lines))


if __name__ == "__main__":
    main()
