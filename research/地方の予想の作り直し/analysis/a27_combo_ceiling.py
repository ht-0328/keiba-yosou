"""組の券種の上限: 全部の組の確定オッズを知っていたとしたら、馬連・ワイド・馬単・3連複・3連単でどこまで取れるか。

    uv run python "research/地方の予想の作り直し/analysis/a27_combo_ceiling.py" 12

組の券種は、買う時刻の予想から作った「払戻の見込み」で選んできた。回収率が伸びない理由が「組の確率が当たっていない」のか
「払戻の見込みが外れている」のかを分けるために、払戻の見込みを確定オッズそのものに差し替えて数える。

- 物差し1（控除とかたより）: 確定オッズの帯ごとに、全部の組を同じ額ずつ買ったときの回収率。
- 物差し2（上限・買う時刻の予想）: 期待値 = 買う時刻の予想から作った組の確率 × 確定の組のオッズ。帯ごとの回収率。
- 物差し3（上限・確定の単勝オッズも知っていた予想）: 組の確率を、確定の単勝オッズを材料にした予想（a11）から作ったとき。
- 物差し4（券種の間のねじれ）: 確定の単勝オッズから作った市場の組の確率 × 確定の組のオッズ。単勝の売れ方と組の売れ方の食い違いだけで取れるか。
- 物差し5（今の買い方）: 期待値 = 組の確率 × 払戻の見込み（a12 の式）。帯ごとの回収率と、確定オッズ ÷ 払戻の見込みの中央。
物差し 1〜4 は確定オッズを使うので、実際には買えない。上限を知るための数字。最後の評価の期間は読まない。
出力は reports/地方の予想の作り直し/27-組の券種の上限.md。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))

import a12_candidates  # noqa: E402
import a15_rate_grid  # noqa: E402
import combo  # noqa: E402
import common  # noqa: E402
import frame  # noqa: E402

TICKETS = ("馬連", "ワイド", "馬単", "3連複", "3連単")
PERIOD_NAMES = ("作る", "選ぶ")
EV_EDGES = np.array([0.8, 1.0, 1.2, 1.5, 2.0, 3.0])
EV_LABELS = ["〜0.8", "0.8〜1.0", "1.0〜1.2", "1.2〜1.5", "1.5〜2.0", "2.0〜3.0", "3.0〜"]
TWIST_EDGES = np.array([0.5, 0.65, 0.8, 0.95, 1.1, 1.3, 1.6])
TWIST_LABELS = ["〜0.5", "0.5〜0.65", "0.65〜0.8", "0.8〜0.95", "0.95〜1.1", "1.1〜1.3", "1.3〜1.6", "1.6〜"]
ODDS_EDGES = {2: np.array([5, 10, 20, 50, 100, 300]), 3: np.array([10, 30, 100, 300, 1000, 3000])}
ODDS_LABELS = {2: ["〜5倍", "〜10倍", "〜20倍", "〜50倍", "〜100倍", "〜300倍", "300倍〜"], 3: ["〜10倍", "〜30倍", "〜100倍", "〜300倍", "〜1000倍", "〜3000倍", "3000倍〜"]}
MEASURES = {"odds": "1. 確定オッズの帯（全部の組を同じ額ずつ）", "ev_model": "2. 上限: 買う時刻の予想の確率 × 確定の組のオッズ",
            "ev_teacher": "3. 上限: 確定の単勝オッズも知っていた予想の確率 × 確定の組のオッズ", "twist": "4. 券種の間のねじれ: 確定の単勝オッズから作った組の確率 × 確定の組のオッズ",
            "ev_hat": "5. 今の買い方: 買う時刻の予想の確率 × 払戻の見込み"}
SIZE = 19          # 馬番 1〜18


class Tally:
    """帯ごとの点数・的中・払戻の合計と、的中した組の払戻（上位5件を除くため）。"""

    def __init__(self) -> None:
        self.counts: dict[tuple[str, int, str], np.ndarray] = {}
        self.wins: dict[tuple[str, int, str], list[tuple[int, float]]] = {}
        self.ratios: dict[tuple[str, int], list[tuple[int, float]]] = {}

    def add(self, ticket: str, period: int, measure: str, bands: np.ndarray, paid: np.ndarray, size: int) -> None:
        key = (ticket, period, measure)
        if key not in self.counts:
            self.counts[key] = np.zeros((size, 3))
            self.wins[key] = []
        total = self.counts[key]
        total[:, 0] += np.bincount(bands, minlength=size)
        hit = paid > 0
        if hit.any():
            total[:, 1] += np.bincount(bands[hit], minlength=size)
            total[:, 2] += np.bincount(bands[hit], weights=paid[hit], minlength=size)
            self.wins[key] += list(zip(bands[hit].tolist(), paid[hit].tolist()))

    def rows(self, ticket: str, measure: str, labels: list[str]) -> list[list[object]]:
        out = []
        for at, label in enumerate(labels):
            cells: list[object] = [label]
            for period in range(len(PERIOD_NAMES)):
                key = (ticket, period, measure)
                if key not in self.counts or self.counts[key][at, 0] == 0:
                    cells += ["－", "－", "－", "－"]
                    continue
                n, hits, paid = self.counts[key][at]
                top5 = sum(sorted((value for band, value in self.wins[key] if band == at), reverse=True)[:5])
                cells += [f"{int(n):,}", common.pct(hits / n, 2), common.pct(paid / n), common.pct((paid - top5) / max(n - 5, 1))]
            out.append(cells)
        return out


def dense(nos: np.ndarray, values: np.ndarray, horses: int, ordered: bool) -> np.ndarray:
    """馬番で引ける表（無い組は 0）。順不同の券種は、どの並びで引いても同じ値にする。"""
    shape = (SIZE,) * horses
    out = np.zeros(shape)
    a, b = nos[:, 0], nos[:, 1]
    if horses == 2:
        out[a, b] = values
        if not ordered:
            out[b, a] = values
        return out
    c = nos[:, 2]
    out[a, b, c] = values
    if not ordered:
        for x, y, z in ((a, c, b), (b, a, c), (b, c, a), (c, a, b), (c, b, a)):
            out[x, y, z] = values
    return out


def ticket_table(ticket: str, exacta: np.ndarray, trifecta: np.ndarray) -> np.ndarray:
    if ticket == "馬単":
        return exacta
    if ticket == "馬連":
        return combo.quinella(exacta)
    if ticket == "3連単":
        return trifecta
    trio = combo.trio(trifecta)
    return trio if ticket == "3連複" else combo.wide(trio)


def odds_by_race(ticket: str) -> tuple[dict[str, slice], np.ndarray, np.ndarray]:
    """確定オッズの表を、レースごとに切り出せる形で読む（レースの番号 → 行の範囲、馬番の配列、オッズの配列）。"""
    table = pq.read_table(common.DATA / f"final-odds-{ticket}.parquet", read_dictionary=["race_id"]).to_pandas()
    table = table.sort_values("race_id", kind="stable").reset_index(drop=True)
    codes = table["race_id"].cat.codes.to_numpy()
    starts = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1]])
    ends = np.r_[starts[1:], len(codes)]
    names = table["race_id"].cat.categories[codes[starts]]
    return {str(name): slice(int(start), int(end)) for name, start, end in zip(names, starts, ends)}, table[["a", "b", "c"]].to_numpy().astype(int), table["odds"].to_numpy()


def prepare(offset: int) -> pd.DataFrame:
    table = frame.deck(offset, "作る＋選ぶ").sort_values(["race_id", "horse_no"]).reset_index(drop=True)
    table["pw"] = frame.normalize_in_race(table, "won_full")
    close = 1.0 / (table["win"] * np.exp(table["drift_full"].clip(-1.5, 1.5)))
    table["q"] = (close / close.groupby(table["race_id"]).transform("sum")).to_numpy()
    final = (1.0 / table["final_odds"]).where(table["final_odds"] > 0, 1e-9).fillna(1e-9)
    table["q_final"] = (final / final.groupby(table["race_id"]).transform("sum")).to_numpy()
    teacher = pd.read_parquet(common.DATA / "teacher.parquet")[["race_id", "horse_no", "pw"]].rename(columns={"pw": "pw_teacher"})
    table = table.merge(teacher, on=["race_id", "horse_no"], how="left")
    table["pw_teacher"] = frame.normalize_in_race(table.assign(pw_teacher=table["pw_teacher"].fillna(1e-9)), "pw_teacher")
    return table


def race_combos(ticket: str, table: pd.DataFrame, saved: dict, won: dict):
    """レースごとに、売られていた組の配列（期間・確定オッズ・払戻・確率いろいろ・払戻の見込み）を順に返す。"""
    horses = 3 if ticket in ("3連複", "3連単") else 2
    ordered = ticket in ("馬単", "3連単")
    where, nos_all, odds_all = odds_by_race(ticket)
    lam_model, lam_market = saved["lambdas"]["model"], saved["lambdas"]["market"]
    race_ids = table["race_id"].to_numpy()
    starts = np.flatnonzero(np.r_[True, race_ids[1:] != race_ids[:-1]])
    ends = np.r_[starts[1:], len(race_ids)]
    periods = np.where(table["race_date"].to_numpy() < common.VALID_FROM, 0, 1)
    columns = {name: table[name].to_numpy() for name in ("horse_no", "pw", "q", "q_final", "pw_teacher", "frame_no")}
    for start, end in zip(starts, ends):
        race_id = str(race_ids[start])
        n = end - start
        if n < 4 or race_id not in where or np.isnan(columns["pw"][start:end]).any() or np.isnan(columns["q"][start:end]).any():
            continue
        no = columns["horse_no"][start:end].astype(int)
        rows = where[race_id]
        final = dense(nos_all[rows], odds_all[rows], horses, ordered)
        paid_table = np.zeros((SIZE,) * horses)
        for a, b, c, payout in won.get((race_id, ticket), []):
            hit = np.array([[a, b, c]])
            paid_table += dense(hit, np.array([payout / 100.0]), horses, ordered) * (paid_table[tuple(hit[0, :horses])] == 0)
        combos = a12_candidates.combos_of(ticket, n, columns["frame_no"][start:end])
        picked = tuple(no[combos[:, at]] for at in range(horses))
        odds = final[picked]
        sold = odds > 0
        if not sold.any():
            continue
        combos = combos[sold]
        market_now = a12_candidates.lookup(ticket_table(ticket, *combo.order_probabilities(columns["q"][start:end], *lam_market)), combos)
        yield {"race_id": race_id, "period": int(periods[start]), "odds": odds[sold], "paid": paid_table[picked][sold],
               "model": a12_candidates.lookup(ticket_table(ticket, *combo.order_probabilities(columns["pw"][start:end], *lam_model)), combos),
               "teacher": a12_candidates.lookup(ticket_table(ticket, *combo.order_probabilities(columns["pw_teacher"][start:end], *lam_model)), combos),
               "market_final": a12_candidates.lookup(ticket_table(ticket, *combo.order_probabilities(columns["q_final"][start:end], *lam_market)), combos),
               "market_now": market_now, "pay_hat": np.maximum(a12_candidates.payout_hat(market_now, saved["payout"][ticket]), 100.0) / 100.0}


def run_ticket(ticket: str, table: pd.DataFrame, saved: dict, won: dict, tally: Tally) -> None:
    horses = 3 if ticket in ("3連複", "3連単") else 2
    floor = a15_rate_grid.P_MIN[ticket]
    for race in race_combos(ticket, table, saved, won):
        period, odds, paid = race["period"], race["odds"], race["paid"]
        tally.add(ticket, period, "odds", np.digitize(odds, ODDS_EDGES[horses]), paid, len(ODDS_LABELS[horses]))
        tally.add(ticket, period, "twist", np.digitize(race["market_final"] * odds, TWIST_EDGES), paid, len(TWIST_LABELS))
        for measure, p, price in (("ev_model", race["model"], odds), ("ev_teacher", race["teacher"], odds), ("ev_hat", race["model"], race["pay_hat"])):
            keep = p >= floor
            if not keep.any():
                continue
            bands = np.digitize(p[keep] * price[keep], EV_EDGES)
            tally.add(ticket, period, measure, bands, paid[keep], len(EV_LABELS))
            if measure == "ev_hat":
                tally.ratios.setdefault((ticket, period), []).extend(zip(bands.tolist(), (odds[keep] / race["pay_hat"][keep]).tolist()))


def ratio_rows(tally: Tally, ticket: str) -> list[list[object]]:
    out = []
    for at, label in enumerate(EV_LABELS):
        cells: list[object] = [label]
        for period in range(len(PERIOD_NAMES)):
            values = [value for band, value in tally.ratios.get((ticket, period), []) if band == at]
            cells.append(f"{np.median(values):.2f}" if values else "－")
        out.append(cells)
    return out


def main() -> None:
    common.lower_priority()
    offset = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    saved = json.loads((common.DATA / f"combo-params-K{offset}-full.json").read_text(encoding="utf-8"))
    table = prepare(offset)
    won = a12_candidates.winners(frame.payouts())
    tally = Tally()
    head = ["帯"] + [f"{name}期間の{item}" for name in PERIOD_NAMES for item in ("点数", "的中率", "回収率", "上位5件を除く")]
    out = [f"# 組の券種の上限（発走 {offset} 分前・予想 full）", "",
           "物差し 1〜4 は確定の組のオッズを使うので、実際には買えない（上限を知るための数字）。物差し 5 だけが、買う時刻に分かることで選んだ成績。",
           "物差し 2・3・5 は、確率の下限（券種ごと）を満たす組だけ。払戻は確定の値。最後の評価の期間は含めていない。", ""]
    for ticket in TICKETS:
        run_ticket(ticket, table, saved, won, tally)
        horses = 3 if ticket in ("3連複", "3連単") else 2
        out += [f"## {ticket}", ""]
        for measure, title in MEASURES.items():
            labels = ODDS_LABELS[horses] if measure == "odds" else TWIST_LABELS if measure == "twist" else EV_LABELS
            out += [f"### {title}", "", common.table(head, tally.rows(ticket, measure, labels)), ""]
        out += ["### 確定の組のオッズ ÷ 払戻の見込み の中央（物差し 5 の帯ごと）", "", common.table(["帯", *[f"{name}期間" for name in PERIOD_NAMES]], ratio_rows(tally, ticket)), ""]
        (common.REPORTS / "27-組の券種の上限.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
        print(f"{ticket}: 済み", flush=True)
    print("\n".join(out))


if __name__ == "__main__":
    main()
