"""的中率が高いのに回収率が 100% に届かない原因を数える（12 項目のうち、1着固定・中央どうしの決着・地方の馬を2、3着に入れる条件・券種の使い分け・見積もりの外れ方）。

    python c31_tickets.py 14

決めごとは docs/交流重賞の重点改善-先に決めたこと.md の 3。出力は graded/30-原因の分析-頭と券種.md と data/firsts-<時刻>.csv。
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import g_common as g
import g_points as points
from c22_boards import PERIODS, Seen
from c23_types import cuts
from c25_shapes import fields, settled
from g_common import base, common
from g_field import Field

LATER = PERIODS[1:]
CHEAP = 30.0          # 枠と馬番の使い分けの線（券種の担当の決まり。見込みの倍率がこれより低ければ枠）
LINE = 2.0


def roi(part: pd.DataFrame) -> str:
    return "－" if not part["stake"].sum() else f"{part['paid'].sum() / part['stake'].sum() * 100:.0f}%"


# ---- 1着固定 ----

def head_table(seen: Seen) -> pd.DataFrame:
    """レースごとの、◎ の条件と、◎ を1着に固定した単勝・馬単（相手2頭）・3連単（相手3頭）の精算。"""
    first = seen.horses[seen.horses["pop"] == 1].set_index("race_id")
    out = seen.races[seen.races["usable"]].set_index("race_id")
    out = out.assign(won=(first["finish"] == 1).astype(float), hoped=first["m"], top_jra=first["is_jra"].astype(bool))
    board = points.marked(seen)
    for ticket, count in (("単勝", 1), ("馬単", 2), ("3連単", 6)):
        table = points.ranked(board[(board["ticket"] == ticket) & board["top_a"]], "p")
        table = table[table["n"] <= count].groupby("race_id")[["stake", "paid"]].sum()
        out[f"{ticket}_stake"], out[f"{ticket}_paid"] = table["stake"], table["paid"]
    return out.reset_index()


def head_cuts(table: pd.DataFrame) -> dict[str, pd.Series]:
    """◎ の条件での分け方（文書の3のとおり）。"""
    ratio = table["second"] / table["favorite"]
    own = {"全部": pd.Series("全部", index=table.index), "◎の単勝": pd.cut(table["favorite"], [0, 1.5, 2.0, 3.0, 99], labels=["1.5倍以下", "1.6〜2.0倍", "2.1〜3.0倍", "3.1倍以上"]).astype(str),
           "◎は中央か地方か": table["top_jra"].map({True: "中央", False: "地方"}), "2番人気の単勝 ÷ ◎の単勝": pd.cut(ratio, [0, 1.3, 2.0, 3.0, 999], labels=["1.3倍まで", "1.3〜2倍", "2〜3倍", "3倍より上"]).astype(str)}
    rest = cuts(table)
    return own | {name: rest[name] for name in ("中央の馬の頭数", "競馬場", "競馬場の大きさ", "距離", "格", "頭数", "年齢", "牝馬限定")}


def head_rows(table: pd.DataFrame) -> tuple[list[list[object]], dict[str, int]]:
    """条件ごとの、◎ の勝率（実際／見込み）と、1着固定の3つの券種の回収率。"""
    rows, count = [], {"区切り": 0, "勝率の型": 0, "3期間とも100%超": 0, "券種の欄": 0}
    for title, key in head_cuts(table).items():
        for value in sorted(key.unique(), key=str):
            part = table[key == value]
            by = {period: part[part["period"] == period] for period in PERIODS}
            early = part[part["period"].isin(["前", "作る"])]
            spread = np.sqrt((early["hoped"] * (1 - early["hoped"])).sum())
            z = (early["won"] - early["hoped"]).sum() / spread if spread else 0.0
            signs = {np.sign((one["won"] - one["hoped"]).sum()) for one in by.values() if len(one)}
            typed = abs(z) >= LINE and len(signs) == 1
            cells = [f"{one['won'].mean() * 100:.0f}／{one['hoped'].mean() * 100:.0f}%（{len(one)}）" if len(one) else "－" for one in by.values()]
            for ticket in ("単勝", "馬単", "3連単"):
                back = [one[f"{ticket}_paid"].sum() / one[f"{ticket}_stake"].sum() if one[f"{ticket}_stake"].sum() else np.nan for one in by.values()]
                count["券種の欄"] += 1
                count["3期間とも100%超"] += all(value > 1 for value in back[1:])
                cells.append("／".join("－" if value != value else f"{value * 100:.0f}" for value in back))
            count["区切り"] += 1
            count["勝率の型"] += typed
            rows.append([title, value, *cells, f"{z:+.1f}", "続いている" if typed else ""])
    return rows, count


# ---- 中央どうしの決着と、地方の馬 ----

def finish_rows(seen: Seen) -> list[list[object]]:
    """中央の馬が1・2着（1・2・3着）を占めたレースの割合と、そのレースでの券種ごとの払戻の真ん中。"""
    side = seen.horses.set_index(["race_id", "horse_no"])["is_jra"]
    rows = []
    for ticket, names in (("馬連", ("a", "b")), ("3連複", ("a", "b", "c"))):
        hit = seen.board[(seen.board["ticket"] == ticket) & (seen.board["payout"] > 0)].drop_duplicates("race_id")
        jra = np.logical_and.reduce([side.reindex(pd.MultiIndex.from_frame(hit[["race_id", name]])).to_numpy(bool) for name in names])
        for text, mask in (("中央だけ", jra), ("地方が入る", ~jra)):
            part = hit[mask]
            rows.append([ticket, text, *[f"{len(part[part['period'] == period]) / max((hit['period'] == period).sum(), 1) * 100:.0f}%・真ん中 {part.loc[part['period'] == period, 'payout'].median():,.0f}円" for period in PERIODS]])
    return rows


def local_bets(field: Field) -> dict[str, list[tuple]]:
    """地1（◎ を除いた、地方でいちばん売れている馬）を2・3着に入れる買い方。"""
    out = {"馬単 ◎→地1": [], "ワイド ◎−地1": [], "馬連 ◎−地1": [], "3連複 ◎−中2−地1": [], "3連単 ◎→中2→地1": [], "3連単 ◎→地1→中2": []}
    for local in field.best_local():
        pair = tuple(sorted((field.top, local)))
        out["馬単 ◎→地1"], out["ワイド ◎−地1"], out["馬連 ◎−地1"] = [("馬単", field.top, local, 0)], [("ワイド", *pair, 0)], [("馬連", *pair, 0)]
        for other in field.partners(1):
            out["3連複 ◎−中2−地1"] = [("3連複", *sorted((field.top, other, local)))]
            out["3連単 ◎→中2→地1"], out["3連単 ◎→地1→中2"] = [("3連単", field.top, other, local)], [("3連単", field.top, local, other)]
    return out


def local_rows(seen: Seen) -> tuple[list[list[object]], int, int]:
    """条件 × 買い方の回収率（作る／選ぶ／最後）。"""
    made = [(field.race_id, *bet, 100, name) for field in fields(seen) for name, bets in local_bets(field).items() for bet in bets]
    table = settled([row[:-1] for row in made], seen.board).assign(shape=[row[-1] for row in made])
    races = seen.races[seen.races["usable"]].set_index("race_id")
    info = {"全部": pd.Series("全部", index=races.index), "距離": pd.cut(races["distance"], [0, 1800, 2000, 9999], labels=["1800m以下", "1801〜2000m", "2001m以上"]).astype(str), "競馬場": (races["venue"] == "45").map({True: "川崎", False: "川崎のほか"}),
            "地1の人気": pd.cut(races["best_local"].fillna(99), [0, 3, 5, 99], labels=["3番人気以内", "4〜5番人気", "6番人気以下"]).astype(str), "中央の馬の頭数": pd.cut(races["jra"], [0, 4, 5, 99], labels=["4頭以下", "5頭", "6頭以上"]).astype(str)}
    names, rows, good, cells = list(dict.fromkeys(table["shape"])), [], 0, 0
    for title, key in info.items():
        for value in sorted(key.unique()):
            part = table[table["race_id"].map(key) == value]
            shown = []
            for name in names:
                back = [one["paid"].sum() / one["stake"].sum() if one["stake"].sum() else np.nan for one in (part[(part["shape"] == name) & (part["period"] == period)] for period in PERIODS)]
                good, cells = good + all(one > 1 for one in back[1:]), cells + 1
                shown.append("／".join("－" if one != one else f"{one * 100:.0f}" for one in back))
            rows.append([title, value, int((key == value).sum()), *shown])
    return [["分け方", "区切り", "レース", *names], *rows], good, cells


# ---- 同じ決着を買う券種どうし ----

def frame_rows(seen: Seen, horse: str, frame: str) -> list[list[object]]:
    """同じ馬どうしの組を、馬番の券種と枠の券種で買ったときの比べ（枠を売っているレースだけ。上から3組）。"""
    number = seen.horses.set_index(["race_id", "horse_no"])["frame"]
    pairs = points.ranked(seen.board[seen.board["ticket"] == horse], "p")
    pairs = pairs[pairs["n"] <= 3].copy()
    for name in ("a", "b"):
        pairs[f"f{name}"] = number.reindex(pd.MultiIndex.from_frame(pairs[["race_id", name]])).to_numpy()
    if frame == "枠連":
        pairs[["fa", "fb"]] = np.sort(pairs[["fa", "fb"]].to_numpy(), axis=1)
    other = seen.board[seen.board["ticket"] == frame][["race_id", "a", "b", "stake", "paid", "price"]].rename(columns={"a": "fa", "b": "fb", "stake": "f_stake", "paid": "f_paid", "price": "f_price"})
    both = pairs.merge(other, on=["race_id", "fa", "fb"])
    both = both[(both["stake"] > 0) & (both["f_stake"] > 0)]
    rows = []
    for text, mask in (("全部", np.ones(len(both), dtype=bool)), (f"見込みの倍率が {CHEAP:.0f} 倍より低い組", both["price"] < CHEAP), (f"{CHEAP:.0f} 倍以上の組", both["price"] >= CHEAP)):
        part = both[mask]
        cells = [f"{one['paid'].sum() / one['stake'].sum() * 100:.0f}% → {one['f_paid'].sum() / one['f_stake'].sum() * 100:.0f}%（{len(one)}組・当たり {(one['paid'] > 0).sum()}→{(one['f_paid'] > 0).sum()}）" if len(one) else "－" for one in (part[part["period"] == period] for period in PERIODS)]
        rows.append([f"{horse} → {frame}", text, *cells])
    return rows


def trio_rows(seen: Seen) -> list[list[object]]:
    """同じ3頭を、3連複 1 点（600 円）で買うか、3連単で買うか（6 通り・◎ が1着の2通り・いちばん当たりやすい1通り）。"""
    trio = points.ranked(seen.board[seen.board["ticket"] == "3連複"], "p")
    head = seen.horses[seen.horses["pop"] == 1].set_index("race_id")["horse_no"]
    exact = seen.board[seen.board["ticket"] == "3連単"].copy()
    exact[["x", "y", "z"]] = np.sort(exact[["a", "b", "c"]].to_numpy(), axis=1)
    rows = []
    for count in (1, 3, 6):
        part = trio[trio["n"] <= count][["race_id", "a", "b", "c", "stake", "paid", "period"]]
        joined = part.rename(columns={"a": "x", "b": "y", "c": "z", "stake": "t_stake", "paid": "t_paid"}).merge(exact[["race_id", "x", "y", "z", "a", "p", "stake", "paid"]], on=["race_id", "x", "y", "z"])
        joined["top"] = joined["a"] == joined["race_id"].map(head)
        best = joined.sort_values("p", ascending=False).drop_duplicates(["race_id", "x", "y", "z"])
        for text, one in (("3連複", part), ("3連単 6通り", joined), ("3連単 ◎が1着の2通り", joined[joined["top"]]), ("3連単 いちばん当たりやすい1通り", best)):
            rows.append([f"上から {count} 組の3頭", text, *[f"{roi(one[one['period'] == period])}（当たり {(one.loc[one['period'] == period, 'paid'] > 0).sum()}）" for period in PERIODS]])
    return rows


# ---- 見積もりの外れ方 ----

def guess_rows(seen: Seen) -> list[list[object]]:
    """当たった組の、実際の払戻 ÷ 買う時刻に見込んだ払戻（実際のオッズが見える券種は、そのオッズ。見えない券種は見積もり）。"""
    hit = seen.board[(seen.board["payout"] > 0) & seen.board["period"].isin(LATER)]
    rows = []
    for ticket in base.TICKETS:
        part = hit[hit["ticket"] == ticket]
        for text, column in (("買う時刻のオッズ", "seen"), ("見積もり", "guess")):
            known = part[part[column] > 0]
            if len(known) < 20:
                continue
            ratio = known["payout"] / 100 / known[column]
            low, middle, high = ratio.quantile([0.25, 0.5, 0.75])
            bands = [f"{ratio[(known[column] >= first) & (known[column] < last)].median():.2f}（{((known[column] >= first) & (known[column] < last)).sum()}）" if ((known[column] >= first) & (known[column] < last)).sum() >= 5 else "－" for first, last in ((0, 5), (5, 20), (20, 100), (100, 1e9))]
            rows.append([ticket, text, len(known), f"{middle:.2f}", f"{low:.2f}〜{high:.2f}", common.pct(((ratio > 2) | (ratio < 0.5)).mean(), 0), *bands])
    return rows


def main() -> None:
    common.lower_priority()
    moment = sys.argv[1]
    seen = Seen.read(moment)
    heads = head_table(seen)
    heads.to_csv(g.DATA / f"firsts-{moment}.csv", index=False, encoding="utf-8-sig")
    rows, count = head_rows(heads)
    local, good, cells = local_rows(seen)
    lines = [f"# 原因の分析 2: 1着固定・中央どうし・地方の馬・券種の使い分け（発走 {moment} 分前）", "", "- もとの対象（競走格 A・B・C）だけ。どの期間も、もう見た期間。「前」は確定の単勝で選んだ参考。◎ = いちばん売れている馬。1点 100 円。", "",
             "## 1着固定はどの条件で効くか", "", "- ◎の勝率の欄は 実際／見込み（レース数）。回収率の欄は 前／作る／選ぶ／最後（%）。馬単は相手2頭、3連単は当たりやすい順に6点。",
             f"- 区切り {count['区切り']} のうち、◎ の勝率が見込みとはっきり違い、4つの期間とも同じ向きのものは {count['勝率の型']}。回収率が作る・選ぶ・最後とも 100% を超えた欄は {count['3期間とも100%超']} / {count['券種の欄']}。", "",
             common.table(["分け方", "区切り", *[f"◎の勝率 {period}" for period in PERIODS], "単勝", "馬単", "3連単", "差（標準誤差の何倍・前＋作る）", "型"], rows), "",
             "## 中央どうしの決着", "", common.table(["券種", "決着", *[f"{period}（割合・払戻）" for period in PERIODS]], finish_rows(seen)), "",
             "## 地方の馬を2・3着に入れる買い方（条件ごとの回収率。前／作る／選ぶ／最後）", "", f"- {cells} の欄のうち、作る・選ぶ・最後とも 100% を超えたのは {good}。", "", common.table(local[0], local[1:]), "",
             "## 枠連と馬連・枠単と馬単（同じ馬どうしの組を、当たりやすい順に3組。馬番の券種の回収率 → 枠の券種の回収率）", "", common.table(["券種", "組", *PERIODS], frame_rows(seen, "馬連", "枠連") + frame_rows(seen, "馬単", "枠単")), "",
             "## 3連複と3連単（同じ3頭を買うとき）", "", common.table(["買う3頭", "買い方", *PERIODS], trio_rows(seen)), "",
             "## 買う時刻の見込みの払戻と、実際の払戻の違い（当たった組だけ。作る＋選ぶ＋最後）", "", "- 1.00 より大きければ、見込みより多く戻った。", "",
             common.table(["券種", "見込みのもと", "当たり", "真ん中", "半分が入る幅", "2倍以上ずれた割合", "5倍まで", "5〜20倍", "20〜100倍", "100倍〜"], guess_rows(seen)), ""]
    g.write(g.OUT / "30-原因の分析-頭と券種.md", lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
