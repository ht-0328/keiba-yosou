"""学びを移す: 「市場からのずれ」を、確定オッズのある長い期間（2019 年〜）で学び、買う時刻のオッズに当てはめる。

    uv run python "research/地方の予想の作り直し/analysis/a32_transfer.py" 12               # 年ごとに学び直す
    uv run python "research/地方の予想の作り直し/analysis/a32_transfer.py" 12 --quarterly   # 四半期ごとに学び直す
    uv run python "research/地方の予想の作り直し/analysis/a32_transfer.py" 12 --final       # 最後の評価の期間の予想を保存する（成績は数えない）

買う時刻のオッズは 2024 年からしか無いので、今の2段目（a09）は短い期間でしか学べず、材料も絞っている。
一方、確定オッズは 2016 年からある。そこで「市場の確率を出発点に、材料を全部足して、市場からのずれを学ぶ」モデル（a30 と同じ作り）を
確定オッズで学び、当てるときだけ市場の確率を買う時刻のもの（または、締め切りの見立て = 買う時刻のオッズ × 予想したオッズの動き）に差し替える。

- 区切り（年か四半期）のレースには、その初日より前（2019 年〜）の確定オッズと着順だけで学んだモデルを使う（買う時刻に見えないものは、当てる側に入れない）。
- 比べる予想: 今の2段目／ずれを移したもの（市場 = 買う時刻）／ずれを移したもの（市場 = 締め切りの見立て）／今の2段目との平均。
- 物差し: 勝ち馬の対数尤度と、単勝の回収率（レースごとに期待値がいちばん高い馬を1点。期待値の帯と、購入率の線ごと）。
最後の評価の期間は当てない・読まない。出力は data/transfer-K<K>.parquet と reports/地方の予想の作り直し/32-学びを移した予想.md。
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import a08_deck  # noqa: E402
import a21_softmax  # noqa: E402
import a28_value_model  # noqa: E402
import a30_teacher_full as teacher  # noqa: E402
import a36_teacher_variants as variants  # noqa: E402
import common  # noqa: E402
import frame  # noqa: E402

BEST_TREES = 250          # a30 が 2019〜2020 年で学び 2021 年で確かめて選んだ数（ここでは選び直さない）
BASE_ROWS_YEARS = 2020
MARKETS = {"now": "市場 = 買う時刻", "close": "市場 = 締め切りの見立て"}
METHODS = {"p_binary": "今の2段目", "p_now": "ずれを移す（市場 = 買う時刻）", "p_close": "ずれを移す（市場 = 締め切りの見立て）", "p_mix": "今の2段目と、ずれを移す（締め切りの見立て）の平均"}
BANDS = a28_value_model.BANDS
RATES = a28_value_model.RATES
# 学ぶ側のモデルの形（a36 が 2022〜2023 年の成績で比べたもの）。名前は環境変数 LOCAL_REBUILD_SHAPE で選ぶ。指定が無ければ a30 と同じ形
SHAPES = {
    "": {"names": ["s1"], "shrink": 1.0, "tag": ""},
    "b5": {"names": ["s1", "s2", "s3", "s4", "s5"], "shrink": 1.0, "tag": "-b5"},          # 乱数の種を変えた5つの平均
}


def shape() -> dict[str, object]:
    """学ぶ側のモデルの形（平均する形の名前・ずれの倍率・ファイル名に付ける印）。"""
    return SHAPES[os.environ.get("LOCAL_REBUILD_SHAPE", "")]


def file_tag(quarterly: bool, period: str = "作る＋選ぶ") -> str:
    """予想を保存するファイル名の印（形・学び直しの間隔・期間）。"""
    return str(shape()["tag"]) + ("-q" if quarterly else "") + ("-final" if period == "最後" else "")


def drift_raw(past: pd.DataFrame, features: list[str], base_rows: int, part: pd.DataFrame) -> np.ndarray:
    """``past`` で学んだモデル（形ごと）の「市場からのずれ」を ``part`` に当て、平均して倍率を掛ける。"""
    chosen = shape()
    total = np.zeros(len(part))
    for name in chosen["names"]:
        overrides, scale, half_life = variants.SHAPES[name]
        trees = max(30, int(round(BEST_TREES * scale * (len(past) / base_rows) ** 0.5)))
        total += variants.fit(past, features, trees, overrides, half_life).predict(part[features], raw_score=True)
    return total / len(chosen["names"]) * float(chosen["shrink"])


def apply_rows(offset: int, materials: list[str], period: str = "作る＋選ぶ") -> pd.DataFrame:
    """当てる側の表: 買う時刻の表（``period`` の分）に、材料を全部と能力の予想を付ける。レースの順に並べる。"""
    return with_materials(frame.deck(offset, period), materials)


def with_materials(deck: pd.DataFrame, materials: list[str]) -> pd.DataFrame:
    """買う時刻の表 ``deck`` に、材料を全部と能力の予想を付ける（a52 が作る 2022〜2023 年の表にも同じものを使う）。"""
    keep = ["race_id", "horse_no", "race_date", "year", "ran", "win", "drift_full", "won_full", "won", "win_payout", "venue_cat"]
    table = deck[keep].merge(pd.read_parquet(common.FEATURES, columns=["race_id", "horse_no", *materials], filters=[("year", ">=", int(deck["year"].min()))]), on=["race_id", "horse_no"], how="left")
    table[materials] = table[materials].astype("float32")
    for family in a08_deck.abilities():          # 使う種類は a08 と同じ（あとから別の種類ができても変わらない）
        name = f"a_{family}"
        table = table.merge(pd.read_parquet(common.DATA / f"ability-{family}.parquet").rename(columns={"score": name}), on=["race_id", "horse_no"], how="left")
        table[f"{name}_c"] = table[name] - table.groupby("race_id")[name].transform("mean")
        table[f"{name}_rank"] = table.groupby("race_id")[name].rank(ascending=False, method="first")
    table["venue_cat"] = table["venue_cat"].astype("float32")
    return table[table["win"] > 0].sort_values(["race_date", "race_id", "horse_no"]).reset_index(drop=True)


def with_market(table: pd.DataFrame, kind: str) -> pd.DataFrame:
    """市場の材料を、買う時刻のオッズ（now）か、締め切りの見立て（close）で作る。列の名前は、学んだときと同じ。"""
    odds = table["win"] if kind == "now" else table["win"] * np.exp(table["drift_full"].clip(-1.5, 1.5))
    out = table.copy()
    inverse = 1.0 / odds
    out["m_prob"] = inverse / inverse.groupby(out["race_id"]).transform("sum")
    out["m_log_prob"] = np.log(out["m_prob"])
    out["m_rank"] = odds.groupby(out["race_id"]).rank(method="first")
    out["m_top1"] = out.groupby("race_id")["m_prob"].transform("max")
    out["m_entropy"] = (-(out["m_prob"] * out["m_log_prob"])).groupby(out["race_id"]).transform("sum")
    return out


def blocks(rows: pd.DataFrame, quarterly: bool) -> list[tuple[str, str]]:
    """当てる期間の区切り（初日, 次の区切りの初日）。年ごとか、四半期ごと。その初日より前のレースだけで学ぶ。"""
    months = sorted(rows["race_date"].str[:7].unique())
    starts = sorted({f"{month[:4]}-{(int(month[5:7]) - 1) // 3 * 3 + 1:02d}-01" if quarterly else f"{month[:4]}-01-01" for month in months})
    return list(zip(starts, [*starts[1:], "2099-01-01"]))


def predict(offset: int, quarterly: bool = False, period: str = "作る＋選ぶ") -> pd.DataFrame:
    """``period`` のレースの勝つ確率。どの区切りも、その初日より前のレースだけで学ぶ（最後の評価の期間を当てるときは、その中の前の区切りの結果も学びに入る）。"""
    train, features = teacher.load(frame.PERIODS[period][1])
    return predict_rows(train, features, apply_rows(offset, [name for name in features if name.startswith("f_")], period), quarterly)


def predict_rows(train: pd.DataFrame, features: list[str], rows: pd.DataFrame, quarterly: bool = False) -> pd.DataFrame:
    """``rows``（with_materials の出力）の勝つ確率。どの区切りも、``train`` のうちその初日より前のレースだけで学ぶ。"""
    started = time.perf_counter()
    base_rows = int((train["year"] <= BASE_ROWS_YEARS).sum())
    for kind in MARKETS:
        rows[f"p_{kind}"] = np.nan
    for first, end in blocks(rows, quarterly):
        past = train[train["race_date"] < first]
        mask = ((rows["race_date"] >= first) & (rows["race_date"] < end)).to_numpy()
        parts = {kind: with_market(rows[mask], kind) for kind in MARKETS}
        parts = {kind: part[part["m_log_prob"].notna().to_numpy()] for kind, part in parts.items()}
        stacked = pd.concat(list(parts.values()), ignore_index=True)          # 市場の材料だけが違う2通りを、同じモデルにまとめて当てる
        raws = np.split(drift_raw(past, features, base_rows, stacked), np.cumsum([len(part) for part in parts.values()])[:-1])
        for (kind, part), raw in zip(parts.items(), raws):
            p = a21_softmax.group_softmax(raw + part["m_log_prob"].to_numpy(dtype=float), a21_softmax.race_starts(part["race_id"]))
            rows.loc[part.index, f"p_{kind}"] = p
        print(f"{first}〜: {len(past):,} 行で学んで当てた（{time.perf_counter() - started:.0f} 秒）", flush=True)
    return rows[["race_id", "horse_no", "p_now", "p_close"]]


def log_likelihood(part: pd.DataFrame, name: str) -> float:
    winners = part[(part["won"] == 1) & part["ran"]]
    return float(np.log(winners[name].clip(lower=1e-6)).mean())


def main() -> None:
    common.lower_priority()
    offset = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    quarterly = "--quarterly" in sys.argv
    if "--final" in sys.argv:
        # 最後の評価の期間は、予想を保存するだけ（当たり具合も成績も、ここでは数えない。数えるのは a34 --final の1回だけ）
        predict(offset, quarterly, "最後").to_parquet(common.DATA / f"transfer-K{offset}{file_tag(quarterly, '最後')}.parquet", index=False)
        return
    path = common.DATA / f"transfer-K{offset}{file_tag(quarterly)}.parquet"
    if not path.exists() or "--refit" in sys.argv:
        predict(offset, quarterly).to_parquet(path, index=False)
    table = frame.deck(offset, "作る＋選ぶ").merge(pd.read_parquet(path), on=["race_id", "horse_no"], how="left")
    table["p_binary"] = frame.normalize_in_race(table, "won_full")
    for name in ("p_now", "p_close"):
        table[name] = frame.normalize_in_race(table.assign(**{name: table[name].fillna(1e-6)}), name)
    table["p_mix"] = (table["p_binary"] + table["p_close"]) / 2.0
    races = {period: table.loc[frame.period_mask(table["race_date"], period), "race_id"].nunique() for period in ("作る", "選ぶ")}
    out = [f"# 学びを移した予想（単勝・発走 {offset} 分前）", "",
           "「市場からのずれ」を確定オッズのある 2019 年からのレースで学び、買う時刻のオッズに当てはめた。期待値 = 勝つ確率 × 買う時刻のオッズ × 予想したオッズの動き（今の2段目のもの）。",
           "レースごとに期待値がいちばん高い馬（勝つ確率 5% 以上）を1点。払戻は確定の値。最後の評価の期間は含めていない。", ""]
    rows = []
    for period in ("作る", "選ぶ"):
        part = table[frame.period_mask(table["race_date"], period)]
        rows.append([period, f"{log_likelihood(part, 'm_prob'):.4f}", *[f"{log_likelihood(part, name):.4f}" for name in METHODS]])
    out += ["## 勝ち馬の対数尤度（0 に近いほど良い）", "", common.table(["期間", "買う時刻の市場", *METHODS.values()], rows), ""]
    head = ["帯・線", "作る期間の点数", "的中率", "回収率", "上位5件を除く", "選ぶ期間の点数", "的中率 ", "回収率 ", "上位5件を除く ", "備考"]
    for name, title in METHODS.items():
        table["pw"] = table[name]
        table["value"] = table[name] * table["win"] * np.exp(table["drift_full"].clip(-1.5, 1.5))
        best = a28_value_model.picks(table, "value")
        parts = {period: best[frame.period_mask(best["race_date"], period)] for period in ("作る", "選ぶ")}
        rows = []
        for low, high in zip(BANDS[:-1], BANDS[1:]):
            cells = [f"期待値 {low:.2f}〜{high:.2f}" if high < 99 else f"期待値 {low:.2f}〜"]
            for period in ("作る", "選ぶ"):
                cells += a28_value_model.summary(parts[period][(parts[period]["value"] >= low) & (parts[period]["value"] < high)])
            rows.append(cells + [""])
        for rate in RATES:
            line = float(parts["作る"]["value"].nlargest(max(1, int(round(races["作る"] * rate)))).min())
            cells = [f"購入率 {rate:.0%} の線（期待値 {line:.2f} 以上）"]
            for period in ("作る", "選ぶ"):
                cells += a28_value_model.summary(parts[period][parts[period]["value"] >= line])
            rows.append(cells + [f"選ぶ期間の購入率 {common.pct((parts['選ぶ']['value'] >= line).sum() / races['選ぶ'])}"])
        out += [f"## {title}", "", common.table(head, rows), ""]
    (common.REPORTS / f"32-学びを移した予想{'（四半期ごとに学び直し）' if quarterly else ''}{shape()['tag']}.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
