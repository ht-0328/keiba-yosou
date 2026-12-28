"""買い方の成績を、利用者の指示の「必ず提出する検証結果」（■16）の項目どおりに出す。

``evaluate`` に、対象の全レース（母数）と買い目と、予想できなかったレースの理由を渡すと、成績の辞書と Markdown を返す。
買い目の表に ``rank``（買う時刻の人気）・``odds``（買う時刻のオッズ）の列があれば、人気別・オッズ帯別も出す。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

import base
import common
import money
import settle as old

GROUPS = {"購入機会": ("対象レース", "予想できたレース", "買い目を出したレース", "買い目提示率", "購入レース", "購入率", "見送り", "1日の購入レース", "開催日", "買い目の無い日", "データ不足", "中止・不成立", "結果の欠け"),
          "的中": ("的中レース", "レースの的中率", "買い目の的中率", "平均点数", "的中の払戻の平均", "的中の払戻の中央", "最大連敗", "最長の的中なしの日数"),
          "収益": ("購入額", "払戻額", "純利益", "回収率", "1レースの利益", "最大の落ち込み", "黒字の日の割合", "黒字の月の割合"),
          "安定": ("95%の幅の下", "95%の幅の上", "払戻の上位1件を除いた回収率", "払戻の上位5件を除いた回収率", "払戻の上位10件を除いた回収率", "返還の点数")}
RATES = ("買い目提示率", "購入率", "レースの的中率", "買い目の的中率", "回収率", "黒字の日の割合", "黒字の月の割合", "95%の幅の下", "95%の幅の上",
         "払戻の上位1件を除いた回収率", "払戻の上位5件を除いた回収率", "払戻の上位10件を除いた回収率")
CANCELLED = "9"          # データ区分 9 = レース中止
#: 交流重賞の格の名前。ダートグレードの格の無い交流重賞（霧島賞など）は NO_GRADE にまとめる。
GRADE_NAMES = {"A": "JpnI・GI", "B": "JpnII", "C": "JpnIII"}
NO_GRADE = "格なし"
ODDS_EDGES = [0, 2, 5, 10, 20, 50, 100, 300, 1000, float("inf")]
VENUE = {"30": "門別", "35": "盛岡", "36": "水沢", "42": "浦和", "43": "船橋", "44": "大井", "45": "川崎", "46": "金沢", "47": "笠松", "48": "名古屋", "50": "園田", "51": "姫路", "54": "高知", "55": "佐賀", "83": "帯広"}


@dataclass
class Result:
    title: str
    values: dict[str, float]
    settled: pd.DataFrame
    races: pd.DataFrame
    slices: dict[str, pd.DataFrame] = field(default_factory=dict)


def evaluate(title: str, races: pd.DataFrame, bets: pd.DataFrame, book: money.Book, unpredicted: set[str] | None = None) -> Result:
    """``races`` は対象の全レース（中止も入れて渡す）。``unpredicted`` は、データが足りず予想できなかったレース。"""
    unpredicted = unpredicted or set()
    outside = set(bets["race_id"]) - set(races["race_id"])
    if outside:
        raise ValueError(f"対象の外のレースの買い目があります: {sorted(outside)[:3]}")
    finished = set(book.payouts["race_id"])
    held = races[races["race_id"].isin(finished)]          # 中止のレースと、手元に払戻が無いレースは精算できないので、成績の母数には入れず、数だけ別々に出す
    cancelled = int((~races["race_id"].isin(finished) & (races["stage"] == CANCELLED)).sum()) if "stage" in races else 0
    done = money.settle(bets[bets["race_id"].isin(finished)], book)
    frame = pd.DataFrame({"race_id": held["race_id"], "race_date": held["date"], "predictable": ~held["race_id"].isin(unpredicted)})
    universe = old.Universe(frame)
    values = old.summary(done, universe)
    shown = bets.loc[bets["race_id"].isin(finished), "race_id"].nunique()
    low, high = old.interval(old.day_frame(done, universe))
    values.update({"買い目を出したレース": shown, "買い目提示率": shown / max(len(held), 1), "見送り": len(held) - shown, "データ不足": len(unpredicted & set(held["race_id"])),
                   "95%の幅の下": low, "95%の幅の上": high, "中止・不成立": cancelled, "結果の欠け": len(races) - len(held) - cancelled})
    info = races.set_index("race_id")
    done["race_date"] = done["race_id"].map(info["date"])
    keys = {"年": done["race_date"].str[:4], "四半期": done["race_date"].str[:4] + "-" + ((done["race_date"].str[5:7].astype(int) + 2) // 3).astype(str) + "期", "月": done["race_date"].str[:7],
            "競馬場": done["race_id"].map(info["venue"]).map(VENUE), "券種": done["ticket"]}
    if "rank" in done:
        keys["人気"] = done["rank"]
    if "odds" in done:
        keys["オッズ帯"] = pd.cut(done["odds"], ODDS_EDGES, right=False).astype(str)
    if races["target"].eq(base.GRADED).any():
        keys["格"] = grade_names(done["race_id"].map(info["grade"]), done["race_id"].map(info["target"]))
        keys["レース名"] = done["race_id"].map(info["name"])
    slices = {name: old.by(done, key) for name, key in keys.items()} if len(done) else {}
    return Result(title, values, done, races, slices)


def grade_names(grades: pd.Series, targets: pd.Series) -> pd.Series:
    """格別の表の見出し。格の無い交流重賞は「格なし」、交流重賞でないレースは欠損（表に出さない）。"""
    return grades.map(GRADE_NAMES).where(targets.ne(base.GRADED) | grades.isin(list(GRADE_NAMES)), NO_GRADE)


def shown(name: str, value: float) -> str:
    if value != value:
        return "－"
    return common.pct(value) if name in RATES else f"{value:,.0f}" if float(value).is_integer() or abs(value) >= 1000 else f"{value:,.2f}"


def markdown(results: list[Result], detail: bool = True) -> str:
    """成績の表（1列 = 1つの買い方）と、切り口ごとの表。"""
    out = []
    for group, names in GROUPS.items():
        out += [f"### {group}", "", common.table(["項目", *[result.title for result in results]], [[name, *[shown(name, result.values.get(name, float("nan"))) for result in results]] for name in names]), ""]
    for result in results if detail else []:
        for name, table in result.slices.items():
            rows = [[key, f"{int(row.点数):,}", f"{int(row.レース):,}", f"{int(row.的中):,}", common.pct(row.的中率), common.pct(row.回収率)] for key, row in table.iterrows()]
            out += [f"### {result.title}: {name}別", "", common.table([name, "点数", "レース", "的中", "的中率", "回収率"], rows), ""]
    return "\n".join(out)


def line(result: Result) -> str:
    """1行のまとめ（途中の比べ用）。"""
    v = result.values
    return (f"{result.title}: 購入 {v['購入レース']:.0f}/{v['対象レース']:.0f}（{common.pct(v['購入率'])}）・平均 {v['平均点数']:.1f} 点・的中 {common.pct(v['レースの的中率'])}・回収率 {common.pct(v['回収率'])}"
            f"（{common.pct(v['95%の幅の下'], 0)}〜{common.pct(v['95%の幅の上'], 0)}・上位5件を除くと {common.pct(v['払戻の上位5件を除いた回収率'])}）")
