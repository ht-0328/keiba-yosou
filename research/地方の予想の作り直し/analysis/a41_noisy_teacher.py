"""学ぶときの市場にも、買う時刻と同じ「締め切りの読みの誤差」を入れる（単勝）。

    LOCAL_REBUILD_SHAPE=b5 uv run python "research/地方の予想の作り直し/analysis/a41_noisy_teacher.py"            # 学んで比べる
    LOCAL_REBUILD_SHAPE=b5 uv run python "research/地方の予想の作り直し/analysis/a41_noisy_teacher.py" --report   # 保存した予想で比べるだけ

学びを移した予想（a32）は、正確な確定オッズで「市場からのずれ」を学び、使うときだけ誤差のある「締め切りの見立て」を渡す。
学んだときより市場が当てにならないので、材料（能力・近走など）に置く重みが足りないはずである。そこで、学ぶ側の確定オッズに誤差を足してから学ぶ。

- 誤差の集まり: 2024 年 1〜3 月で学んだオッズの動きの予想を 2024 年 4〜6 月に当てたときの外れ（作る期間より前だけ）。
  確定オッズの帯と、勝った馬かどうかで分けて持つ（勝つ馬は締め切りまでに余計に売れるので、見立ては勝つ馬を高めに外す）。
- 学ぶ行ごとに、同じ帯・同じ勝ち負けの外れを1つ引いて「見立てのオッズ = 確定オッズ ÷ exp(外れ)」を作り、市場の材料と出発点を作り直す。引き方は乱数の種ごとに変える。
- 学ぶ区切り・当てる側の表・木の本数は a32（年ごと）と同じ。
- 採る決まり（見る前に決めた）: 作る期間の勝ち馬の対数尤度が a32 より良く、レースごとの差の平均 ÷ 標準誤差 が 2 を超えること。
最後の評価の期間は読まない。出力は data/noisy-K12.parquet と reports/地方の予想の作り直し/41-誤差を入れて学ぶ.md。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import a09_stage2  # noqa: E402
import a16_strategies as plans  # noqa: E402
import a21_softmax  # noqa: E402
import a30_teacher_full as teacher  # noqa: E402
import a32_transfer as transfer  # noqa: E402
import a34_transfer_plans as transfer_plans  # noqa: E402
import a36_teacher_variants as variants  # noqa: E402
import a39_ability_sets  # noqa: E402
import a40_stack  # noqa: E402
import common  # noqa: E402
import frame  # noqa: E402
import settle  # noqa: E402

OFFSET = 12
SEEDS = (1, 2, 3)
NOISE_TRAIN_UNTIL, NOISE_UNTIL = "2024-04-01", "2024-07-01"
DRIFT_TREES = 200
ODDS_EDGES = np.log([2.0, 4.0, 8.0, 16.0, 40.0])
PATH = common.DATA / f"noisy-K{OFFSET}.parquet"


def band(odds: np.ndarray) -> np.ndarray:
    return np.searchsorted(ODDS_EDGES, np.log(odds))


def noise_pool() -> dict[tuple[int, int], np.ndarray]:
    """(確定オッズの帯, 勝ったか) → 見立ての外れ（log(確定) − log(見立て)）の集まり。"""
    _, sets, usable = a09_stage2.load(OFFSET)
    train = usable[usable["race_date"] < NOISE_TRAIN_UNTIL]
    check = usable[(usable["race_date"] >= NOISE_TRAIN_UNTIL) & (usable["race_date"] < NOISE_UNTIL)]
    model = a09_stage2.fit(train, sets["full"], "drift", DRIFT_TREES, 1)
    miss = check["drift"].to_numpy(dtype=float) - model.predict(check[sets["full"]]).clip(-1.5, 1.5)
    bands, won = band(check["final_odds"].to_numpy(dtype=float)), check["won"].to_numpy(dtype=int)
    return {(level, flag): miss[(bands == level) & (won == flag)] for level in range(len(ODDS_EDGES) + 1) for flag in (0, 1)}


def noisy_market(train: pd.DataFrame, pool: dict[tuple[int, int], np.ndarray], rng: np.random.Generator) -> pd.DataFrame:
    """学ぶ行の確定オッズに外れを足して、市場の材料を作り直す。その帯の外れが少なすぎるときは、同じ勝ち負けの全部の帯から引く。"""
    odds = train["win_odds"].to_numpy(dtype=float)
    bands, won = band(odds), train["won"].to_numpy(dtype=int)
    miss = np.zeros(len(train))
    for (level, flag), values in pool.items():
        rows = (bands == level) & (won == flag)
        source = values if len(values) >= 30 else np.concatenate([found for (_, other), found in pool.items() if other == flag])
        miss[rows] = rng.choice(source, size=int(rows.sum()))
    seen = pd.DataFrame({"race_id": train["race_id"].to_numpy(), "win": np.maximum(odds * np.exp(-miss), 1.0)})
    market = transfer.with_market(seen, "now")
    out = train.copy()
    for name in ("m_prob", "m_log_prob", "m_rank", "m_top1", "m_entropy"):
        out[name] = market[name].to_numpy()
    return out


def predict() -> pd.DataFrame:
    started = time.perf_counter()
    pool = noise_pool()
    print("外れの標準偏差（帯ごと 負け・勝ち）:", [(level, round(float(pool[level, 0].std()), 2), round(float(pool[level, 1].std()), 2), round(float(pool[level, 1].mean()), 2), len(pool[level, 1]))
                                    for level in range(len(ODDS_EDGES) + 1)], flush=True)
    train, features = teacher.load(frame.PERIODS["作る＋選ぶ"][1])
    rows = transfer.apply_rows(OFFSET, [name for name in features if name.startswith("f_")])
    base_rows = int((train["year"] <= transfer.BASE_ROWS_YEARS).sum())
    rows["p_noisy"] = np.nan
    for first, end in transfer.blocks(rows, False):
        past = train[train["race_date"] < first]
        trees = max(30, int(round(transfer.BEST_TREES * (len(past) / base_rows) ** 0.5)))
        part = transfer.with_market(rows[(rows["race_date"] >= first) & (rows["race_date"] < end)], "close")
        part = part[part["m_log_prob"].notna().to_numpy()]
        raw = np.zeros(len(part))
        for seed in SEEDS:
            model = variants.fit(noisy_market(past, pool, np.random.default_rng(seed)), features, trees, {"seed": seed}, 0.0)
            raw += model.predict(part[features], raw_score=True) / len(SEEDS)
            print(f"{first}〜 種 {seed}（{time.perf_counter() - started:.0f} 秒）", flush=True)
        rows.loc[part.index, "p_noisy"] = a21_softmax.group_softmax(raw + part["m_log_prob"].to_numpy(dtype=float), a21_softmax.race_starts(part["race_id"]))
    return rows[["race_id", "horse_no", "p_noisy"]]


def report() -> None:
    table = transfer_plans.load(OFFSET, False).merge(pd.read_parquet(PATH), on=["race_id", "horse_no"], how="left")
    table = table.sort_values(["race_date", "race_id", "horse_no"]).reset_index(drop=True)
    table["pw_no"] = frame.normalize_in_race(table.assign(p_noisy=table["p_noisy"].fillna(1e-6)), "p_noisy")
    table["ev_no"] = table["pw_no"] * table["win"] * np.exp(table["move_tw"].clip(-1.5, 1.5))
    table["order_no"] = table.groupby("race_id")["pw_no"].rank(ascending=False, method="first")
    parts = {period: table[frame.period_mask(table["race_date"], period)].copy() for period in ("作る", "選ぶ")}
    rows = []
    for period, part in parts.items():
        base, new = (a40_stack.winner_log(part, part[name].to_numpy(dtype=float)) for name in ("pw_tr", "pw_no"))
        mean, ratio = a39_ability_sets.gain(new, base)
        rows.append([period, f"{base.mean():.4f}", f"{new.mean():.4f}", f"{mean:+.4f}", f"{ratio:+.1f}"])
    pay = frame.payouts()
    dates = table.drop_duplicates("race_id").set_index("race_id")["race_date"]
    plan_rows, half_rows = [], []
    for kind, title in (("tw", "学びを移した予想"), ("no", "誤差を入れて学んだ予想")):
        for rate in transfer_plans.RATES:
            line = transfer_plans.line_for(parts["作る"], kind, rate)
            pieces = []
            for period, part in parts.items():
                done = settle.settle(plans.plan_bets(part, plans.Plan(title, p_min=transfer_plans.P_MIN, ev_min=line), kind), pay, frame.refunds(part))
                plan_rows.append([title, f"{rate:.0%}", f"{line:.2f}", period, *transfer_plans.cells(done, frame.universe(part))])
                pieces.append(done)
            both = pd.concat(pieces, ignore_index=True)
            half_rows.append([title, f"{rate:.0%}", *transfer_plans.half_cells(both, both["race_id"].map(dates))])
    out = [f"# 学ぶときの市場にも、締め切りの読みの誤差を入れる（単勝・発走 {OFFSET} 分前）", "",
           "誤差は作る期間より前（2024 年 4〜6 月）だけで測った。最後の評価の期間は含めていない。採る決まり（見る前に決めた）: 作る期間の「差 ÷ 標準誤差」が 2 を超えること。", "",
           "## 勝ち馬の対数尤度（0 に近いほど良い）", "", common.table(["期間", "学びを移した予想", "誤差を入れて学んだ予想", "差", "差 ÷ 標準誤差"], rows), "",
           "## 単勝1点の成績（期待値のオッズの動きは「勝ったときの動き」）", "",
           common.table(["予想", "購入率の線", "期待値の線", "期間", *transfer_plans.KEYS, "回収率の 95% の幅"], plan_rows), "",
           "## 半年ごとの回収率（買ったレースの数）", "", common.table(["予想", "購入率の線", *transfer_plans.HALVES], half_rows), ""]
    (common.REPORTS / "41-誤差を入れて学ぶ.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


def main() -> None:
    common.lower_priority()
    if "--report" not in sys.argv:
        predict().to_parquet(PATH, index=False)
    report()


if __name__ == "__main__":
    main()
