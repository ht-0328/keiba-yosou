"""複勝の「買う価値」を買う時刻から当てる: 締め切りの複勝オッズ・3着以内に来たときの払戻・払戻そのものを、買う時刻の材料から当てる。

    uv run python "research/地方の予想の作り直し/analysis/a33_place_value.py" 12

複勝の上限（a31）では、確定の複勝オッズを知っていれば、期待値 1.0 以上の馬の回収率が最低の採用の線を超えた。買う時刻の複勝オッズのままでは届かない。
差は「買う時刻の複勝オッズが、締め切りまでに動く」こと。そこで、締め切りの側を買う時刻から当てる形を3つ作って比べる。

- 動き: 複勝オッズ（下）の動き log(確定 ÷ 買う時刻) を当てる。期待値 = 3着以内の確率 × 買う時刻の複勝オッズ × exp(動き)。
- 来たときの払戻: 3着以内に来た馬だけで、log(実際の払戻 ÷ 買う時刻の複勝オッズ) を学ぶ。期待値 = 3着以内の確率 × 買う時刻の複勝オッズ × exp(それ)。
- 払戻をじかに: 1 円あたりの複勝の払戻（来なければ 0。上を切る）を当てる。
- 月 M のレースは、M の 1 日より前のレースだけで学ぶ。木の本数は 2024 年で学び 2025 年 1〜6 月で確かめた数（作る期間の中だけで決める）。
- 8 頭以上のレースだけ（7 頭以下は複勝が 2 着まで）。買い方は2通り: 見込みが線以上の馬を全部／レースごとに見込みがいちばん高い馬を1点。
最後の評価の期間は当てない・読まない。出力は data/place-value-K<K>.parquet と reports/地方の予想の作り直し/33-複勝の買う価値.md。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import a09_stage2  # noqa: E402
import common  # noqa: E402
import frame  # noqa: E402

PARAMS = {"learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 200, "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 10.0,
          "max_bin": 127, "verbose": -1, "num_threads": a09_stage2.THREADS, "seed": 1}
RETURN_CAP = 15.0
MIN_FIELD = 8
BANDS = [0.0, 0.8, 0.9, 1.0, 1.05, 1.1, 1.2, 1.35, 99.0]
RATES = [0.05, 0.10, 0.20, 0.30]
METHODS = {"ev_now": "買う時刻の複勝オッズのまま", "ev_move": "動き（確定の複勝オッズを当てる）", "ev_hit": "来たときの払戻", "ev_direct": "払戻をじかに", "ev_mix": "来たときの払戻と、じかにの平均"}


def learnable(deck: pd.DataFrame) -> pd.DataFrame:
    """学べる行: 出走して、買う時刻と確定の複勝オッズがある、8 頭以上のレースの馬。"""
    return deck[deck["ran"] & deck["known"] & (deck["plo"] > 0) & (deck["final_plo"] > 0) & (deck["m_field"] >= MIN_FIELD)]


def targets(usable: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, pd.Series, str]]:
    """当てるもの → (学ぶ行, 目的の値, 目的関数)。"""
    placed = usable[usable["place_payout"] > 0]
    return {"move": (usable, np.log(usable["final_plo"] / usable["plo"]).clip(-2.0, 2.0), "huber"),
            "hit": (placed, np.log(placed["place_payout"] / 100.0 / placed["plo"]).clip(-2.0, 2.0), "huber"),
            "direct": (usable, (usable["place_payout"].fillna(0) / 100.0).clip(upper=RETURN_CAP), "regression")}


def fit(rows: pd.DataFrame, label: pd.Series, objective: str, features: list[str], trees: int, valid: tuple[pd.DataFrame, pd.Series] | None = None) -> lgb.Booster:
    params = dict(PARAMS, objective=objective, metric="l2")
    sets = [lgb.Dataset(valid[0][features], valid[1])] if valid is not None else []
    callbacks = [lgb.early_stopping(80, verbose=False)] if valid is not None else []
    return lgb.train(params, lgb.Dataset(rows[features], label), num_boost_round=trees, valid_sets=sets, callbacks=callbacks)


def pilot(usable: pd.DataFrame, features: list[str]) -> dict[str, int]:
    early = usable[usable["race_date"] < a09_stage2.PILOT_TRAIN_UNTIL]
    late = usable[(usable["race_date"] >= a09_stage2.PILOT_TRAIN_UNTIL) & (usable["race_date"] < a09_stage2.PILOT_VALID_UNTIL)]
    out = {"_rows": len(early)}
    for name, (rows, label, objective) in targets(early).items():
        check_rows, check_label, _ = targets(late)[name]
        model = fit(rows, label, objective, features, 2000, (check_rows, check_label))
        out[name] = max(30, int(model.best_iteration or model.current_iteration()))
    return out


def predict(offset: int) -> pd.DataFrame:
    deck, sets, _ = a09_stage2.load(offset)
    deck = deck[deck["race_date"] < common.TEST_FROM]
    usable = learnable(deck)
    features = sets["full"]
    trees = pilot(usable, features)
    print("木の本数:", trees, flush=True)
    months = sorted(month for month in deck["race_date"].str[:7].unique() if month >= a09_stage2.FIRST_MONTH)
    month_of = deck["race_date"].str[:7]
    out = deck[["race_id", "horse_no"]].copy()
    for name in ("move", "hit", "direct"):
        out[name] = np.nan
    started = time.perf_counter()
    for month in months:
        train = usable[usable["race_date"] < f"{month}-01"]
        scale = (len(train) / trees["_rows"]) ** 0.5
        test = month_of == month
        for name, (rows, label, objective) in targets(train).items():
            model = fit(rows, label, objective, features, max(30, int(round(trees[name] * scale))))
            out.loc[test, name] = model.predict(deck.loc[test, features])
        print(f"{month}: 学ぶ {len(train):,} 行（{time.perf_counter() - started:.0f} 秒）", flush=True)
    return out[month_of >= a09_stage2.FIRST_MONTH]


def summary(rows: pd.DataFrame) -> list[str]:
    if rows.empty:
        return ["0", "－", "－", "－"]
    paid = rows["paid"]
    top5 = paid.nlargest(5).sum()
    return [f"{len(rows):,}", common.pct((paid > 0).mean()), common.pct(paid.mean()), common.pct((paid.sum() - top5) / max(len(rows) - 5, 1))]


def prepare(offset: int) -> pd.DataFrame:
    table = frame.deck(offset, "作る＋選ぶ").merge(pd.read_parquet(common.DATA / f"place-value-K{offset}.parquet"), on=["race_id", "horse_no"], how="left")
    table = table[(table["m_field"] >= MIN_FIELD) & (table["plo"] > 0)].copy()
    table["p3"] = frame.normalize_in_race(table, "top3_full", 3.0)
    table["ev_now"] = table["p3"] * table["plo"]
    table["ev_move"] = table["p3"] * table["plo"] * np.exp(table["move"])
    table["ev_hit"] = table["p3"] * table["plo"] * np.exp(table["hit"])
    table["ev_direct"] = table["direct"]
    table["ev_mix"] = (table["ev_hit"] + table["ev_direct"]) / 2.0
    table["paid"] = table["place_payout"].fillna(0) / 100.0
    return table


def method_rows(table: pd.DataFrame, name: str, races: dict[str, int]) -> list[list[object]]:
    ran = table[table["ran"] & table[name].notna()]          # 出走しなかった馬は返還なので、成績に数えない
    pool = table[table[name].notna()]
    best = pool.loc[pool.groupby("race_id")[name].idxmax()]
    best = best[best["ran"]]
    rows = []
    for low, high in zip(BANDS[:-1], BANDS[1:]):
        cells: list[object] = [f"見込み {low:.2f}〜{high:.2f}（全部の馬）" if high < 99 else f"見込み {low:.2f}〜（全部の馬）"]
        for period in ("作る", "選ぶ"):
            cells += summary(ran[frame.period_mask(ran["race_date"], period) & (ran[name] >= low) & (ran[name] < high)])
        rows.append(cells + [""])
    for rate in RATES:
        build = best[frame.period_mask(best["race_date"], "作る")]
        line = float(build[name].nlargest(max(1, int(round(races["作る"] * rate)))).min())
        cells = [f"購入率 {rate:.0%} の線（見込み {line:.2f} 以上・レースごとに1点）"]
        for period in ("作る", "選ぶ"):
            cells += summary(best[frame.period_mask(best["race_date"], period) & (best[name] >= line)])
        check = best[frame.period_mask(best["race_date"], "選ぶ")]
        rows.append(cells + [f"選ぶ期間の購入率 {common.pct((check[name] >= line).sum() / races['選ぶ'])}"])
    return rows


def main() -> None:
    common.lower_priority()
    offset = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    path = common.DATA / f"place-value-K{offset}.parquet"
    if not path.exists() or "--refit" in sys.argv:
        predict(offset).to_parquet(path, index=False)
    table = prepare(offset)
    whole = frame.deck(offset, "作る＋選ぶ")
    races = {period: whole.loc[frame.period_mask(whole["race_date"], period), "race_id"].nunique() for period in ("作る", "選ぶ")}
    head = ["帯・線", "作る期間の点数", "的中率", "回収率", "上位5件を除く", "選ぶ期間の点数", "的中率 ", "回収率 ", "上位5件を除く ", "備考"]
    out = [f"# 複勝の買う価値（発走 {offset} 分前）", "",
           f"{MIN_FIELD} 頭以上のレース。払戻は確定の複勝の払戻。購入率は、全部のレース（{MIN_FIELD - 1} 頭以下も含む）に対する割合。最後の評価の期間は含めていない。", ""]
    for name, title in METHODS.items():
        out += [f"## {title}", "", common.table(head, method_rows(table, name, races)), ""]
    (common.REPORTS / "33-複勝の買う価値.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
