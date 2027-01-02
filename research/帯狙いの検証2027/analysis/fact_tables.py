"""事実の表: 百万馬券の条件・選別・上位3頭の拾い方・人気薄と危険な人気馬（docs/01 の 5 の 1〜4番）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .obi_rules import CHECK_YEARS, DESIGN_YEARS, OBI_YEN

#: 払戻の段の線（10万円・100万円）と、その名前。
_BIG_YEN = 100_000
_ALL, _BIG, _OBI = "全部のレース", "3連単 10万円以上", "百万馬券"
#: 印の付いた馬（消 と無印は入れない）。
_MARKED = ["◎", "○", "▲", "△", "☆", "注"]
#: 人気薄の線（10番人気以下）と、人気馬の線（3番人気まで）。
_LONGSHOT, _FAVORITE = 10, 3
_PERIODS = (("線を決める期間", DESIGN_YEARS), ("固定して評価する期間", CHECK_YEARS))


class FactTables:
    """``race_tables`` はレース単位の条件と払戻の置き場、``horses`` は馬ごとの予想と印（``RaceTable.horses``）、``upset`` は荒れ具合の予想。"""

    def __init__(self, race_tables: Path, horses: pd.DataFrame, upset: pd.DataFrame) -> None:
        ids = pd.read_pickle(race_tables / "ids.pkl")
        features = pd.read_pickle(race_tables / "features.pkl")
        evaluation = pd.read_pickle(race_tables / "evaluation.pkl")
        races = pd.concat([ids, features.drop(columns=["競馬場"]), evaluation], axis=1)
        races["rid"] = races["レースID"].astype(np.int64)
        races["year"] = races["開催日"].dt.year
        races["百万"] = races["3連単の払戻"] >= OBI_YEN
        trifecta = upset[upset["券種"] == "3連単"].assign(rid=lambda frame: frame["race_id"].astype(np.int64)).set_index("rid")
        self._races = races.set_index("rid").join(trifecta[["大荒れ", "超荒れ"]])
        self._horses = horses.join(self._races[["3連単の払戻", "year"]], on="rid", how="inner")

    def conditions(self) -> str:
        """レース条件ごとの、百万馬券の割合と全体との比（2015年から）。"""
        races = self._races[self._races["year"] >= DESIGN_YEARS[0]].copy()
        cuts = {
            "出走頭数": pd.cut(races["出走頭数"], [0, 10, 13, 15, 16, 18], labels=["〜10頭", "11〜13頭", "14〜15頭", "16頭", "17〜18頭"]),
            "芝ダ": races["芝ダ"], "ハンデ戦か": races["ハンデ戦か"], "特別戦か": races["特別戦か"], "クラス": races["クラス"], "馬場状態": races["馬場状態"],
            "1番人気のオッズ": pd.cut(races["1番人気のオッズ"], [0, 2, 3, 4, 100], right=False, labels=["2倍未満", "2〜3倍", "3〜4倍", "4倍以上"]),
            "単勝10倍未満の頭数": pd.cut(races["単勝10倍未満の頭数"], [0, 3, 4, 5, 6, 20], right=False, labels=["〜2頭", "3頭", "4頭", "5頭", "6頭〜"]),
            "市場勝率の上位3頭の合計": pd.cut(races["市場勝率の上位3頭の合計"], [0, 0.45, 0.55, 0.65, 1.0], labels=["〜0.45", "0.45〜0.55", "0.55〜0.65", "0.65〜"]),
            "距離": pd.cut(races["距離"], [0, 1400, 1800, 2200, 4000], labels=["〜1400m", "〜1800m", "〜2200m", "2201m〜"]),
        }
        base = races["百万"].mean()
        parts = [f"全体: {len(races)} レース・百万馬券 {int(races['百万'].sum())}（{base:.4f}）", ""]
        for name, cut in cuts.items():
            for title, years in _PERIODS:
                inside = races["year"].isin(years)
                table = races[inside].groupby(cut[inside], observed=True)["百万"].agg(レース="size", 百万馬券="sum", 割合="mean")
                table["全体との比"] = table["割合"] / races.loc[inside, "百万"].mean()
                parts += [f"#### {name}（{title}）", "", table.round(4).reset_index(names=name).to_markdown(index=False), ""]
        return "\n".join(parts)

    def selection(self) -> str:
        """点数の高い順にレースを選んだとき、百万馬券がどれだけ集まるか。"""
        races = self._races.dropna(subset=["超荒れ"]).copy()
        scores = {
            "荒れ具合の予想（3連単 50万円以上の確率）": races["超荒れ"],
            "荒れ具合の予想（3連単 10万円以上の確率）": races["大荒れ"] + races["超荒れ"],
            "市場だけ（1 − 市場勝率の上位3頭の合計）": 1 - races["市場勝率の上位3頭の合計"],
            "頭数だけ": races["出走頭数"],
        }
        rows = []
        for title, years in _PERIODS:
            inside = races["year"].isin(years)
            label = races.loc[inside, "百万"].to_numpy()
            for name, score in scores.items():
                value = score[inside].to_numpy(dtype=float)
                order = np.argsort(-value, kind="stable")
                row = {"期間": title, "点数": name, "レース": int(inside.sum()), "百万馬券": int(label.sum()), "全体の割合": round(label.mean(), 4),
                       "AUC": round(_auc(value, label), 3)}
                for share in (0.05, 0.10, 0.20):
                    top = label[order[: int(len(order) * share)]]
                    row[f"上位{int(share * 100)}%の中の割合"] = round(top.mean(), 4)
                    row[f"上位{int(share * 100)}%に入った百万馬券"] = round(top.sum() / label.sum(), 3)
                rows.append(row)
        return pd.DataFrame(rows).to_markdown(index=False)

    def coverage(self) -> str:
        """1〜3着が、印の馬・予想の上位 N頭に全部入った割合と、入らなかったときの内訳。"""
        horses = self._horses[self._horses["finish"].between(1, 3)].copy()
        horses["印あり"] = horses["mark"].isin(_MARKED)
        horses["順位"] = self._horses.groupby("rid")["probability"].rank(ascending=False, method="first").reindex(horses.index)
        horses["1着の順位"] = self._horses.groupby("rid")["win_probability"].rank(ascending=False, method="first").reindex(horses.index)
        per_race = horses.groupby("rid").agg(
            頭=("finish", "size"), 印の数=("印あり", "sum"), 最悪の順位=("順位", "max"), 最悪の人気=("popularity", "max"), 払戻=("3連単の払戻", "first"),
            year=("year", "first"))
        winner = horses[horses["finish"] == 1].groupby("rid").agg(勝ち馬の印=("mark", "first"), 勝ち馬の1着の順位=("1着の順位", "min"), 勝ち馬の人気=("popularity", "min"))
        per_race = per_race[per_race["頭"] == 3].join(winner)
        rows = []
        for title, years in _PERIODS:
            for name, inside in ((_ALL, per_race["払戻"] > 0), (_BIG, per_race["払戻"] >= _BIG_YEN), (_OBI, per_race["払戻"] >= OBI_YEN)):
                part = per_race[inside & per_race["year"].isin(years)]
                rows.append({
                    "期間": title, "レース": name, "数": len(part),
                    "1〜3着が全部 印の馬": round((part["印の数"] == 3).mean(), 3), "印の馬が2頭": round((part["印の数"] == 2).mean(), 3),
                    "印の馬が1頭以下": round((part["印の数"] <= 1).mean(), 3),
                    **{f"全部 予想の上位{n}頭": round((part["最悪の順位"] <= n).mean(), 3) for n in (5, 6, 8, 10)},
                    **{f"全部 {n}番人気まで": round((part["最悪の人気"] <= n).mean(), 3) for n in (8, 10)},
                    "勝ち馬が ◎": round((part["勝ち馬の印"] == "◎").mean(), 3), "勝ち馬が印の馬": round(part["勝ち馬の印"].isin(_MARKED).mean(), 3),
                    **{f"勝ち馬が1着の予想の上位{n}頭": round((part["勝ち馬の1着の順位"] <= n).mean(), 3) for n in (1, 3, 5)},
                    "勝ち馬が10番人気以下": round((part["勝ち馬の人気"] >= _LONGSHOT).mean(), 3),
                })
        return pd.DataFrame(rows).T.to_markdown(headers=[])

    def longshots(self) -> str:
        """10番人気以下の馬が3着以内に来る率を、予想の確率 ÷ 市場の見立ての帯ごと・印ごとに。"""
        horses = self._horses[(self._horses["popularity"] >= _LONGSHOT) & self._horses["finish"].notna()].copy()
        horses["来た"] = horses["finish"].between(1, 3)
        horses["比の帯"] = pd.cut(horses["probability"] / horses["market_top3"], [0, 0.7, 0.9, 1.1, 1.3, 1.6, 100], right=False,
                               labels=["〜0.7", "0.7〜0.9", "0.9〜1.1", "1.1〜1.3", "1.3〜1.6", "1.6〜"])
        parts = []
        for title, years in _PERIODS:
            inside = horses[horses["year"].isin(years)]
            for name in ("比の帯", "mark"):
                table = inside.groupby(name, observed=True).agg(
                    頭=("来た", "size"), 来た率=("来た", "mean"), 予想の確率の平均=("probability", "mean"), 市場の見立ての平均=("market_top3", "mean"),
                    複勝の回収率=("place_payout", lambda s: s.mean() / 100.0))
                parts += [f"#### 10番人気以下・{'予想 ÷ 市場の帯' if name == '比の帯' else '印'}ごと（{title}）", "", table.round(4).reset_index().to_markdown(index=False), ""]
        return "\n".join(parts)

    def dangers(self) -> str:
        """1〜3番人気のうち、危険と判定した馬と判定しなかった馬の、4着以下の率と複勝の回収率。"""
        horses = self._horses[(self._horses["popularity"] <= _FAVORITE) & self._horses["finish"].notna()].copy()
        horses["飛んだ"] = horses["finish"] > 3
        rows = []
        for title, years in _PERIODS:
            inside = horses[horses["year"].isin(years)]
            for popularity, part in inside.groupby("popularity"):
                for flag, group in part.groupby("is_danger"):
                    rows.append({"期間": title, "人気": int(popularity), "危険の判定": "あり" if flag else "なし", "頭": len(group),
                                 "4着以下の率": round(group["飛んだ"].mean(), 3), "予想の4着以下の確率の平均": round(group["out_probability"].mean(), 3),
                                 "市場から見た4着以下の率の平均": round(group["market_out"].mean(), 3),
                                 "単勝の回収率": round(group["win_payout"].mean() / 100.0, 3), "複勝の回収率": round(group["place_payout"].mean() / 100.0, 3)})
        return pd.DataFrame(rows).to_markdown(index=False)


def _auc(score: np.ndarray, label: np.ndarray) -> float:
    """点数の高いほうが当たり、となる割合（同点は半分）。"""
    ranks = pd.Series(score).rank().to_numpy()
    positive = label.sum()
    return float((ranks[label].sum() - positive * (positive + 1) / 2) / (positive * (len(label) - positive)))
