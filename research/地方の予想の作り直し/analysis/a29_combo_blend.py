"""組の券種: 組の確定オッズを出発点にして、予想の確率を足すと、どこまで取れるか（上限）。

    uv run python "research/地方の予想の作り直し/analysis/a29_combo_blend.py" 12

a27 で、予想の確率 × 確定の組のオッズ が高い組ほど回収率が低かった（組の市場のほうが、勝つ確率から作った組の確率より当たっている）。
そこで、組が的中するかを「組の確定オッズ」と「予想の確率」の両方から当てる式を作る期間で決め、選ぶ期間で確かめる。

- 式: 的中の確率の logit = c + a·log(1 ÷ 組の確定オッズ) + b·log(予想の組の確率)。b が 0 に近ければ、予想は組の市場に足すものが無い。
- 比べる式: 組の確定オッズだけ／＋買う時刻の予想／＋確定の単勝オッズも知っていた予想／買う時刻に分かることだけ（買う時刻の市場の見立て＋予想）。
- 物差し: 選ぶ期間の対数損失（小さいほど良い）と、期待値（式の確率 × 確定の組のオッズ）の帯ごとの回収率。
確定の組のオッズは買う時刻には分からないので、上の3つは上限。最後の評価の期間は読まない。
出力は reports/地方の予想の作り直し/29-組のオッズを出発点にした上限.md。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import a12_candidates  # noqa: E402
import a15_rate_grid  # noqa: E402
import a27_combo_ceiling as ceiling  # noqa: E402
import common  # noqa: E402
import frame  # noqa: E402

TICKETS = ("馬連", "ワイド", "馬単", "3連複", "3連単")
#: 式の名前 → 材料の列（先頭が出発点）。
FORMULAS = {"組の確定オッズだけ": ("odds",), "＋買う時刻の予想": ("odds", "model"), "＋確定の単勝も知っていた予想": ("odds", "teacher"),
            "買う時刻に分かることだけ": ("market_now", "model")}
EV_EDGES = np.array([0.8, 0.9, 1.0, 1.1, 1.2, 1.5])
EV_LABELS = ["〜0.8", "0.8〜0.9", "0.9〜1.0", "1.0〜1.1", "1.1〜1.2", "1.2〜1.5", "1.5〜"]


def collect(ticket: str, table, saved: dict, won: dict) -> dict[str, np.ndarray]:
    """確率の下限を満たす組の配列（期間・材料の対数・的中・払戻・確定オッズ・払戻の見込み）。"""
    floor = a15_rate_grid.P_MIN[ticket]
    parts: dict[str, list[np.ndarray]] = {name: [] for name in ("period", "odds", "model", "teacher", "market_now", "paid", "price", "pay_hat")}
    for race in ceiling.race_combos(ticket, table, saved, won):
        keep = race["model"] >= floor
        if not keep.any():
            continue
        parts["period"].append(np.full(int(keep.sum()), race["period"], dtype=np.int8))
        parts["odds"].append(-np.log(race["odds"][keep]).astype(np.float32))
        for name in ("model", "teacher", "market_now"):
            parts[name].append(np.log(np.clip(race[name][keep], 1e-9, 1)).astype(np.float32))
        parts["paid"].append(race["paid"][keep].astype(np.float32))
        parts["price"].append(race["odds"][keep].astype(np.float32))
        parts["pay_hat"].append(race["pay_hat"][keep].astype(np.float32))
    return {name: np.concatenate(values) for name, values in parts.items()}


def fit_logistic(x: np.ndarray, y: np.ndarray, rounds: int = 30) -> np.ndarray:
    """ロジスティック回帰（切片つき。ニュートン法）。"""
    design = np.column_stack([np.ones(len(x)), x]).astype(float)
    weight = np.zeros(design.shape[1])
    weight[0] = np.log(max(y.mean(), 1e-6) / (1 - y.mean()))
    for _ in range(rounds):
        p = 1.0 / (1.0 + np.exp(-(design @ weight)))
        gradient = design.T @ (y - p)
        hessian = (design * (p * (1 - p))[:, None]).T @ design + 1e-6 * np.eye(design.shape[1])
        step = np.linalg.solve(hessian, gradient)
        weight += step
        if np.abs(step).max() < 1e-7:
            break
    return weight


def predict(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(weight[0] + x @ weight[1:])))


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def band_rows(ev: np.ndarray, paid: np.ndarray, period: np.ndarray) -> list[list[object]]:
    rows = []
    bands = np.digitize(ev, EV_EDGES)
    for at, label in enumerate(EV_LABELS):
        cells: list[object] = [label]
        for which in (0, 1):
            mask = (bands == at) & (period == which)
            n = int(mask.sum())
            if n == 0:
                cells += ["－", "－", "－", "－"]
                continue
            values = paid[mask]
            top5 = float(np.sort(values)[-5:].sum())
            cells += [f"{n:,}", common.pct(float((values > 0).mean()), 2), common.pct(float(values.mean())), common.pct((float(values.sum()) - top5) / max(n - 5, 1))]
        rows.append(cells)
    return rows


def main() -> None:
    common.lower_priority()
    offset = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    saved = json.loads((common.DATA / f"combo-params-K{offset}-full.json").read_text(encoding="utf-8"))
    table = ceiling.prepare(offset)
    won = a12_candidates.winners(frame.payouts())
    head = ["期待値の帯"] + [f"{name}期間の{item}" for name in ceiling.PERIOD_NAMES for item in ("点数", "的中率", "回収率", "上位5件を除く")]
    out = [f"# 組のオッズを出発点にした上限（発走 {offset} 分前・予想 full）", "",
           "式は作る期間で決めて、選ぶ期間にそのまま当てた。確率の下限（券種ごと）を満たす組だけ。払戻は確定の値。最後の評価の期間は含めていない。",
           "「買う時刻に分かることだけ」以外は、確定の組のオッズを使うので実際には買えない（上限）。", ""]
    for ticket in TICKETS:
        data = collect(ticket, table, saved, won)
        hit = (data["paid"] > 0).astype(float)
        build = data["period"] == 0
        out += [f"## {ticket}（作る {int(build.sum()):,} 組・選ぶ {int((~build).sum()):,} 組）", ""]
        score_rows, tables = [], []
        for name, columns in FORMULAS.items():
            x = np.column_stack([data[column] for column in columns]).astype(float)
            weight = fit_logistic(x[build], hit[build])
            p = predict(x, weight)
            score_rows.append([name, " ・ ".join(f"{value:.3f}" for value in weight[1:]), f"{log_loss(p[build], hit[build]):.5f}", f"{log_loss(p[~build], hit[~build]):.5f}"])
            price = data["pay_hat"] if name == "買う時刻に分かることだけ" else data["price"]
            tables += [f"### {name}: 期待値 = 式の確率 × {'払戻の見込み' if name == '買う時刻に分かることだけ' else '確定の組のオッズ'}", "",
                       common.table(head, band_rows(p * price, data["paid"], data["period"])), ""]
        out += [common.table(["式", "係数（出発点・足した予想）", "作る期間の対数損失", "選ぶ期間の対数損失"], score_rows), "", *tables]
        (common.REPORTS / "29-組のオッズを出発点にした上限.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
        print(f"{ticket}: 済み", flush=True)
    print("\n".join(out))


if __name__ == "__main__":
    main()
