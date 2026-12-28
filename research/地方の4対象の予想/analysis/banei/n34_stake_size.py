"""ばんえいの有力候補: 1点の額を増やしたとき、自分の票で払戻が下がる分を入れた回収率と利益を数える（方式は動かさない）。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/banei/n34_stake_size.py"

有力候補の写し（kept.use()）の、保存済みの買い目（最後の評価のときのもの。1点 100 円）と、確定の票数（sold.parquet）から数える。当たった組の倍率は、自分が買うと

    もとの倍率 ×（票数 + 自分の点数 × 口数）÷（票数 + 口数 × もとの倍率 ÷ 払戻率）

に下がる（口数 = 1点の額 ÷ 100 円。票数は 100 円単位）。同じ券種を何点も買うレースでは、外れた自分の票が売上に足されるので、その分だけ戻る。
入れていないもの: 自分が買ったあとの、ほかの人の動き（倍率の下がった組を、ほかの人が避ける分）。払戻の 10 円未満の切り捨ては、もとの倍率にもう入っている。
出力: banei/16-賭け金を増やしたとき.md
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import runs
import base
import common
import kept
import money

PERIODS = ("作る", "選ぶ", "最後")
MINUTES = (14, 12)
YEN = (100, 200, 300, 500, 1000, 2000, 3000)
YEARS = 3                    # 3期間の長さ（2024-01〜2026-12）
#: 売上から戻る割合。券種の担当が全部の対象で測った値（pools/c04_payout_check.py の RATE）。±0.03 動かしたときの結果も出す。
RATE = {"単勝": 0.788, "馬連": 0.746, "3連複": 0.723}
SHIFT = 0.03
#: お金の計画に使う回収率（自分の票が無いときの値）。
PLANS = (1.10, 1.15, 1.25)


def lowered(odds: np.ndarray, votes: np.ndarray, points: np.ndarray, units: float, rate: np.ndarray) -> np.ndarray:
    """自分が ``units`` 口ずつ買ったあとの、当たった組の倍率。``points`` は、そのレースのその券種で自分が買った点数。"""
    return odds * (votes + points * units) / (votes + units * odds / rate)


def bought(minutes: int) -> pd.DataFrame:
    """3期間の買った組（返還を除く）に、払戻の倍率・そのレースの券種の票数・自分の点数を付けたもの。"""
    book, sold = money.Book.read(), pd.read_parquet(base.DATA / "sold.parquet")
    votes = sold[sold["votes"] > 0].set_index(["race_id", "ticket"])["votes"]
    parts = [money.settle(pd.read_parquet(base.DATA / f"bets-{base.BANEI}-{period}-K{minutes}.parquet").assign(stake=100), book).assign(期間=period) for period in PERIODS]
    bets = pd.concat(parts, ignore_index=True)
    bets = bets[bets["stake"] > 0].reset_index(drop=True)
    return bets.assign(odds=bets["paid"] / 100, votes=[votes.get(key, np.nan) for key in zip(bets["race_id"], bets["ticket"])], points=bets.groupby(["race_id", "ticket"])["ticket"].transform("size"))


def paid_back(bets: pd.DataFrame, yen: int, shift: float = 0.0) -> np.ndarray:
    """1点 ``yen`` 円で買ったときの、1点ごとの払戻（円）。"""
    rate = bets["ticket"].map(RATE).to_numpy() + shift
    return lowered(bets["odds"].to_numpy(), bets["votes"].to_numpy(), bets["points"].to_numpy(), yen / 100, rate) * yen


def results(bets: pd.DataFrame) -> list[list[object]]:
    """1点の額ごとの、回収率（期間・券種）と利益。"""
    rows, plain = [], bets["paid"].sum() / bets["stake"].sum()
    for yen in YEN:
        paid, staked = paid_back(bets, yen), len(bets) * yen
        of = lambda mask: common.pct(paid[mask.to_numpy()].sum() / (int(mask.sum()) * yen))
        swing = "〜".join(common.pct(paid_back(bets, yen, shift).sum() / staked) for shift in (-SHIFT, SHIFT))
        rows.append([f"{yen:,} 円", *[of(bets["期間"] == period) for period in PERIODS], common.pct(paid.sum() / staked), f"{(paid.sum() / staked - plain) * 100:+.1f}", swing,
                     *[of(bets["ticket"] == ticket) for ticket in RATE], f"{paid.sum() - staked:+,.0f}", f"{(paid.sum() - staked) / YEARS:+,.0f}"])
    return rows


def plans(bets: pd.DataFrame) -> list[list[object]]:
    """お金の計画の回収率のときの、1年の購入額と利益（自分の票で下がる割合を掛ける）。"""
    plain, rows = bets["paid"].sum() / bets["stake"].sum(), []
    for yen in YEN:
        staked = len(bets) * yen
        kept = paid_back(bets, yen).sum() / staked / plain
        rows.append([f"{yen:,} 円", f"{staked / YEARS:,.0f}", common.pct(kept, 2), *[f"{common.pct(plan * kept)}・{staked / YEARS * (plan * kept - 1):+,.0f} 円" for plan in PLANS]])
    return rows


def pools(bets: pd.DataFrame) -> list[list[object]]:
    """買ったレースの、券種ごとの票数（円にした値）。"""
    races = bets.drop_duplicates(["race_id", "ticket"])
    return [[ticket, f"{len(part):,}", *[f"{part['votes'].quantile(at) * 100:,.0f}" for at in (0.1, 0.5, 0.9)]] for ticket, part in ((ticket, races[races["ticket"] == ticket]) for ticket in RATE)]


def one(minutes: int) -> list[str]:
    bets = bought(minutes)
    lost = int(bets["votes"].isna().sum())
    bets = bets[bets["votes"].notna()]
    return [f"## 発走 {minutes} 分前の買い目（{len(bets):,} 点。票数の無い買い目 {lost} 点は入れない）", "",
            common.table(["1点の額", *PERIODS, "3期間", "自分の票が無いときとの差（点）", f"払戻率を ±{SHIFT} 動かすと", *RATE, "3期間の利益（円）", "1年あたり（円）"], results(bets)), "",
            "### お金の計画の回収率で見た、1年の購入額と利益", "", "回収率は、自分の票が無いときの値（お金の計画の値）に、自分の票を入れても残る割合を掛けたもの。",
            "", common.table(["1点の額", "1年の購入額（円）", "残る割合", *[f"計画が {plan:.0%} のとき" for plan in PLANS]], plans(bets)), "",
            "### 買ったレースの売上（確定。円）", "", common.table(["券種", "レース", "下から1割", "まん中", "上から1割"], pools(bets)), ""]


def main() -> None:
    common.lower_priority()
    kept.use()
    head = ["# ばんえい: 1点の額を増やしたとき", "", "`n34_stake_size.py` が作る表。有力候補の買い目はそのままで、1点の額だけを変えた。3期間とも、もう見た期間。",
            "当たった組の倍率は、自分の票の分だけ下がる（式は道具の頭）。自分が買ったあとに、ほかの人がその組を避ける分は入れていない。", ""]
    text = head + [line for minutes in MINUTES for line in one(minutes)]
    (runs.FOLDER / "16-賭け金を増やしたとき.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("書きました", runs.FOLDER / "16-賭け金を増やしたとき.md", flush=True)


if __name__ == "__main__":
    main()
