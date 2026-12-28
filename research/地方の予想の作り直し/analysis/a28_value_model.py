"""目的変数を変える: 「勝つか」でなく「買う価値（確定の払戻で見た見込み）」をじかに当てる。

    uv run python "research/地方の予想の作り直し/analysis/a28_value_model.py" 12

頭打ちの原因（a20）は、割安に見える馬ほど締め切りまでに売れてオッズが下がること。今の期待値は「全部の馬の平均のオッズの動き」を掛けているが、
払戻を受け取るのは勝ったときだけで、勝った馬は平均より余計に売れている（遅い票ほど当たる）。そこで、次の2つを作って今の期待値と比べる。

- 勝ったときの動き: オッズの動き log(確定 ÷ 買う時刻) を「勝った馬だけ」で学ぶ。期待値 = 勝つ確率 × 買う時刻のオッズ × exp(勝ったときの動き)。
- 払戻をじかに: 1 円あたりの払戻（勝てば確定オッズ・負ければ 0。学ぶときは上を切る）を、買う時刻の材料から当てる。
- 月 M のレースは、M の 1 日より前のレースだけで学ぶ。木の本数は 2024 年で学び 2025 年 1〜6 月で確かめた数（作る期間の中だけで決める）。
- 比べ方: レースごとに見込みがいちばん高い馬（勝つ確率 5% 以上）を1点。見込みの帯ごとの回収率と、購入率の線（作る期間で決めて、選ぶ期間にそのまま当てる）ごとの回収率。
最後の評価の期間は当てない・読まない。出力は data/value-K<K>.parquet と reports/地方の予想の作り直し/28-買う価値をじかに当てる.md。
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

PARAMS = {"learning_rate": 0.03, "num_leaves": 7, "min_data_in_leaf": 300, "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 20.0,
          "max_bin": 63, "verbose": -1, "num_threads": a09_stage2.THREADS, "seed": 1}
RETURN_CAP = 30.0          # 払戻をじかに学ぶときの上の切り方（1 円あたり 30 円まで。大きな払戻1つに引っ張られないため）
P_MIN = 0.05
BANDS = [0.0, 0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5, 2.0, 99.0]
RATES = [0.05, 0.10, 0.20, 0.30]
METHODS = {"ev_now": "今の期待値（平均の動き）", "ev_win": "勝ったときの動き", "ev_direct": "払戻をじかに", "ev_mix": "2つの平均"}


def targets(usable: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, pd.Series, str]]:
    """当てるもの → (学ぶ行, 目的の値, 目的関数)。"""
    winners = usable[usable["won"] == 1]
    paid = (usable["won"] * usable["final_odds"]).clip(upper=RETURN_CAP)
    return {"drift_win": (winners, np.log(winners["final_odds"] / winners["win"]).clip(-2.0, 2.0), "huber"), "direct": (usable, paid, "regression")}


def fit(rows: pd.DataFrame, label: pd.Series, objective: str, features: list[str], trees: int, valid: tuple[pd.DataFrame, pd.Series] | None = None) -> lgb.Booster:
    params = dict(PARAMS, objective=objective, metric="l2")
    sets = [lgb.Dataset(valid[0][features], valid[1])] if valid is not None else []
    callbacks = [lgb.early_stopping(80, verbose=False)] if valid is not None else []
    return lgb.train(params, lgb.Dataset(rows[features], label), num_boost_round=trees, valid_sets=sets, callbacks=callbacks)


def pilot(usable: pd.DataFrame, features: list[str]) -> dict[str, int]:
    """木の本数（作る期間の中だけで決める）。"""
    early = usable[usable["race_date"] < a09_stage2.PILOT_TRAIN_UNTIL]
    late = usable[(usable["race_date"] >= a09_stage2.PILOT_TRAIN_UNTIL) & (usable["race_date"] < a09_stage2.PILOT_VALID_UNTIL)]
    out = {"_rows": len(early)}
    for name, (rows, label, objective) in targets(early).items():
        check_rows, check_label, _ = targets(late)[name]
        model = fit(rows, label, objective, features, 1500, (check_rows, check_label))
        out[name] = max(30, int(model.best_iteration or model.current_iteration()))
    return out


def predict(offset: int) -> pd.DataFrame:
    deck, sets, usable = a09_stage2.load(offset)
    deck = deck[deck["race_date"] < common.TEST_FROM]
    usable = usable[usable["race_date"] < common.TEST_FROM]
    features = sets["full"]
    trees = pilot(usable, features)
    print("木の本数:", trees, flush=True)
    months = sorted(month for month in deck["race_date"].str[:7].unique() if month >= a09_stage2.FIRST_MONTH)
    out = deck[["race_id", "horse_no"]].copy()
    out["drift_win"], out["direct"] = np.nan, np.nan
    month_of = deck["race_date"].str[:7]
    started = time.perf_counter()
    for month in months:
        train = usable[usable["race_date"] < f"{month}-01"]
        scale = (len(train) / trees["_rows"]) ** 0.5
        test = month_of == month
        for name, (rows, label, objective) in targets(train).items():
            model = fit(rows, label, objective, features, max(30, int(round(trees[name] * scale))))
            out.loc[test, name] = model.predict(deck.loc[test, features])
        print(f"{month}: 学ぶ {len(train):,} 行・当てる {int(test.sum()):,} 行（{time.perf_counter() - started:.0f} 秒）", flush=True)
    return out[month_of >= a09_stage2.FIRST_MONTH]


def picks(table: pd.DataFrame, name: str) -> pd.DataFrame:
    """レースごとに、見込みがいちばん高い馬（勝つ確率 P_MIN 以上・買う時刻にオッズのある馬）。出走しなかった馬は返還なので除く。"""
    pool = table[(table["pw"] >= P_MIN) & table[name].notna()]
    best = pool.loc[pool.groupby("race_id")[name].idxmax()]
    return best[best["ran"]].assign(value=best[name], paid=best["win_payout"].fillna(0) / 100.0)


def summary(rows: pd.DataFrame) -> list[str]:
    if rows.empty:
        return ["0", "－", "－", "－"]
    top5 = rows["paid"].nlargest(5).sum()
    return [f"{len(rows):,}", common.pct((rows["paid"] > 0).mean()), common.pct(rows["paid"].mean()), common.pct((rows["paid"].sum() - top5) / max(len(rows) - 5, 1))]


def main() -> None:
    common.lower_priority()
    offset = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    path = common.DATA / f"value-K{offset}.parquet"
    if not path.exists() or "--refit" in sys.argv:
        predict(offset).to_parquet(path, index=False)
    table = frame.deck(offset, "作る＋選ぶ").merge(pd.read_parquet(path), on=["race_id", "horse_no"], how="left")
    table["pw"] = frame.normalize_in_race(table, "won_full")
    table["ev_now"] = table["pw"] * table["win"] * np.exp(table["drift_full"].clip(-1.5, 1.5))
    table["ev_win"] = table["pw"] * table["win"] * np.exp(table["drift_win"])
    table["ev_direct"] = table["direct"]
    table["ev_mix"] = (table["ev_win"] + table["ev_direct"]) / 2.0
    races = {period: table.loc[frame.period_mask(table["race_date"], period), "race_id"].nunique() for period in ("作る", "選ぶ")}
    out = [f"# 買う価値をじかに当てる（単勝・発走 {offset} 分前）", "",
           f"レースごとに見込みがいちばん高い馬（勝つ確率 {P_MIN:.0%} 以上）を1点。払戻は確定の値。最後の評価の期間は含めていない。", ""]
    head = ["帯・線", "作る期間の点数", "的中率", "回収率", "上位5件を除く", "選ぶ期間の点数", "的中率 ", "回収率 ", "上位5件を除く "]
    for name, title in METHODS.items():
        best = picks(table, name)
        parts = {period: best[frame.period_mask(best["race_date"], period)] for period in ("作る", "選ぶ")}
        rows = []
        for low, high in zip(BANDS[:-1], BANDS[1:]):
            cells = [f"見込み {low:.2f}〜{high:.2f}" if high < 99 else f"見込み {low:.2f}〜"]
            for period in ("作る", "選ぶ"):
                cells += summary(parts[period][(parts[period]["value"] >= low) & (parts[period]["value"] < high)])
            rows.append(cells)
        for rate in RATES:
            line = float(parts["作る"]["value"].nlargest(max(1, int(round(races["作る"] * rate)))).min())
            cells = [f"購入率 {rate:.0%} の線（見込み {line:.2f} 以上）"]
            for period in ("作る", "選ぶ"):
                cells += summary(parts[period][parts[period]["value"] >= line])
            rows.append(cells + [f"選ぶ期間の購入率 {common.pct((parts['選ぶ']['value'] >= line).sum() / races['選ぶ'])}"])
        out += [f"## {title}", "", common.table(head + ["備考"], [row + [""] * (len(head) + 1 - len(row)) for row in rows]), ""]
    (common.REPORTS / "28-買う価値をじかに当てる.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
