"""確定の払戻の見込みの係数を、四半期ごとに、それより前のレースだけで学ぶ。学んだ係数で、次の四半期の全部の組の見込みを出し、確かめ用に残す。

    uv run python "research/地方の4対象の予想/analysis/pools/c02_payout_fit.py" 南関東 14

- 学ぶレース: 南関東・ばんえいは自分の対象だけ。高知ファイナルは高知の平地の全レースと合わせ（ファイナルを FOCUS 倍に重く）、交流重賞は南関東と合わせて（交流重賞を FOCUS 倍に重く）学ぶ。
- 答え: 確定オッズの割合（softmax の交差エントロピー）と、実際に当たった組の払戻（log を足し算で当てるガンマ回帰）。確定オッズは、学ぶときの答えにだけ使う。
- 3連複・3連単は組が多いので、学ぶレースを間引く。
出力: models/payout-<対象>-K<分>.json、data/payout-<対象>-K<分>-<券種>.parquet（race_id・a・b・c・odds_hat・payout_hat・odds（確定。確かめ用。あとで取り消した組は NaN）・payout（確定の払戻 ÷ 100。外れは 0）・refund（返還になった組））。
組は、買う時刻に見えていた馬（枠）の全部。あとで取り消した馬の組も入る（選ぶときは区別できないので、選んだあとで返還として外す）。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pool_paths  # noqa: E402
import base  # noqa: E402
import common  # noqa: E402
import money  # noqa: E402
import pool_deck  # noqa: E402
import pool_features as features  # noqa: E402
import pool_order  # noqa: E402
import pool_payout  # noqa: E402
import raw_odds  # noqa: E402

FOCUS = 5.0
RIDGE = 30.0          # 係数を「単勝から読んだ割合そのまま」に引き戻す強さ（レース数の単位）
HIT_RIDGE = 20.0
QUARTERS = ["2024-04-01", "2024-07-01", "2024-10-01", "2025-01-01", "2025-04-01", "2025-07-01", "2025-10-01", "2026-01-01", "2026-04-01"]
#: 係数を学ぶのに要るレースの数（馬連のあるレース用は、別に数える）。
FEWEST, FEWEST_QUINELLA = 60, 300
LIMIT = {"3連複": 5000, "3連単": 1500}
BATCH = {"3連単": 150, "3連複": 300, "複勝": 300, "ワイド": 300}
HELPER = {base.KOCHI_FINAL: pool_deck.OTHERS, base.GRADED: base.SOUTH}
KEYS = ["race_id", "a", "b", "c"]


def deck_of(target: str, minutes: int) -> tuple[pool_deck.Deck, np.ndarray]:
    """対象と、足しに使うレースを日付の順につないだ表と、「対象のレースか」。"""
    own = pool_deck.load(target, minutes)
    if target not in HELPER:
        return own, np.ones(len(own.race_id), dtype=bool)
    helper = pool_deck.load(HELPER[target], minutes)
    if target == base.KOCHI_FINAL:
        helper = helper.take(np.array([race[8:10] == "54" for race in helper.race_id]))
    joined = pool_deck.Deck(**{name: np.concatenate([value, getattr(helper, name)]) for name, value in own.__dict__.items()})
    mine = np.r_[np.ones(len(own.race_id), dtype=bool), np.zeros(len(helper.race_id), dtype=bool)]
    order = np.argsort(joined.date, kind="stable")
    return joined.take(order), mine[order]


def board_of(deck: pool_deck.Deck) -> list[features.Board]:
    """強さの読み取りは重いので、対象ごとに1回だけ行い、全部の券種で使い回す。"""
    parts = [features.board(deck.win[at:at + 400], deck.place_low[at:at + 400], deck.place_high[at:at + 400], deck.bracket[at:at + 400], deck.quinella[at:at + 400], deck.frames[at:at + 400]) for at in range(0, len(deck.race_id), 400)]
    names = [name for name in parts[0].__dict__ if name != "strengths"]
    return features.Board(strengths={name: np.concatenate([part.strengths[name] for part in parts]) for name in parts[0].strengths}, **{name: np.concatenate([getattr(part, name) for part in parts]) for name in names})


def cut(use: features.Board, rows: np.ndarray) -> features.Board:
    return features.Board(strengths={name: value[rows] for name, value in use.strengths.items()}, **{name: value[rows] for name, value in use.__dict__.items() if name != "strengths"})


def final_odds(ticket: str, ids: np.ndarray, target: str) -> pd.DataFrame:
    """確定オッズ（race_id・a・b・c・odds）。学ぶときの答え。"""
    own = pd.read_parquet(base.DATA / f"final-{ticket}.parquet", filters=[("race_id", "in", list(ids))])
    if target != base.KOCHI_FINAL or ticket == "枠単":
        return own
    others = np.array(sorted(set(ids) - set(own["race_id"])))
    if ticket in ("単勝", "複勝", "枠連"):
        raw = pd.read_parquet(common.DATA / "raw-0B41.parquet", columns=["race_id", "raw"], filters=[("which", "==", "final"), ("date", "<", base.FINAL_FROM), ("race_id", "in", list(others))]).reset_index(drop=True)
        seen = raw_odds.parse_o1(raw["raw"])
        grid = seen[{"単勝": "win", "複勝": "place_low", "枠連": "bracket"}[ticket]]
        place = np.nonzero(np.isfinite(grid))
        more = pd.DataFrame({"race_id": raw["race_id"].to_numpy()[place[0]], "a": place[1] + 1, "b": place[2] + 1 if ticket == "枠連" else 0, "c": 0, "odds": grid[place]})
    else:
        more = pd.read_parquet(common.DATA / f"final-odds-{ticket}.parquet", filters=[("race_id", "in", list(others))])
    return pd.concat([own, more], ignore_index=True)


def payout_table(ticket: str, ids: np.ndarray, target: str) -> pd.DataFrame:
    own = pd.read_parquet(base.DATA / "payouts.parquet", columns=[*KEYS, "ticket", "payout"], filters=[("ticket", "==", ticket), ("race_id", "in", list(ids))])
    parts = [own]
    if target == base.KOCHI_FINAL:
        more = pd.read_parquet(common.DATA / "payouts.parquet", columns=[*KEYS, "ticket", "payout"], filters=[("ticket", "==", ticket), ("race_id", "in", list(set(ids) - set(own["race_id"])))])
        parts.append(more)
    table = pd.concat(parts, ignore_index=True)
    table = table[table["a"] > 0].drop(columns="ticket")
    return table.assign(payout=table["payout"] / 100.0)


def keys_of(race: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """レースの番号と組を、1つの整数にする（表どうしを速く合わせるため）。"""
    return ((race.astype(np.int64) * 32 + a) * 32 + b) * 32 + c


def seen_combos(ticket: str, deck: pool_deck.Deck, races: np.ndarray) -> pd.DataFrame:
    """買う時刻に見えていた馬（枠）の、全部の組。"""
    parts = []
    for race in races:
        numbers = np.flatnonzero(np.isfinite(deck.win[race])) + 1
        found = pool_payout.combinations(ticket, numbers, deck.frames[race, numbers - 1])
        parts.append(np.column_stack([np.full(len(found[0]), race), *found]).astype(np.int32))
    return pd.DataFrame(np.concatenate(parts), columns=["race", "a", "b", "c"])


def combos(ticket: str, deck: pool_deck.Deck, target: str) -> pd.DataFrame:
    """発売のあったレースの、見えていた全部の組に、確定オッズと払戻を付けた表（race は deck の行。その順に並ぶ）。"""
    final, pay = final_odds(ticket, deck.race_id, target), payout_table(ticket, deck.race_id, target)
    where = pd.Index(deck.race_id)
    race = where.get_indexer(final["race_id"])
    table = seen_combos(ticket, deck, np.unique(race))
    key = keys_of(*[table[name].to_numpy() for name in ("race", "a", "b", "c")])
    for name, source in (("odds", final), ("payout", pay)):
        found = pd.Series(source[name].to_numpy(float), index=keys_of(where.get_indexer(source["race_id"]), *[source[one].to_numpy(int) for one in "abc"]))
        table[name] = found[~found.index.duplicated()].reindex(key).to_numpy()
    table["payout"] = table["payout"].fillna(0.0)
    return table.assign(race_id=deck.race_id[table["race"].to_numpy()])


def design(ticket: str, table: pd.DataFrame, use: features.Board, power: dict[str, float]) -> np.ndarray:
    """組ごとの材料（レースをまとめて少しずつ計算する）。table は race の順。"""
    race, size = table["race"].to_numpy(), BATCH.get(ticket, 1000)
    out = np.empty((len(table), len(features.names(ticket))), dtype=np.float32)
    for first in range(0, len(use.paid), size):
        low, high = np.searchsorted(race, [first, first + size])
        if high > low:
            rows = np.arange(first, min(first + size, len(use.paid)))
            part = table.iloc[low:high]
            out[low:high] = features.rows(ticket, cut(use, rows), power, race[low:high] - first, *[part[name].to_numpy(int) for name in "abc"])
    return out


def fit_share(x: np.ndarray, race: np.ndarray, target: np.ndarray, weight: np.ndarray, rounds: int = 12) -> np.ndarray:
    """レースの中の softmax を、確定オッズの割合に合わせる（ニュートン法）。weight はレースごとの重み。race は 0 からの続き番号。"""
    center = np.zeros(x.shape[1])
    center[0] = 1.0
    beta, count = center.copy(), len(weight)
    ridge = np.diag(np.full(x.shape[1], RIDGE)) * 0.01
    each = weight[race]
    for _ in range(rounds):
        share = pool_payout.score(x, beta, race, count)
        gradient = x.T @ (each * (target - share)) - ridge @ (beta - center)
        mean = np.stack([np.bincount(race, weights=share * x[:, at], minlength=count) for at in range(x.shape[1])], axis=1)
        bend = (x * (each * share)[:, None]).T @ x - (mean * weight[:, None]).T @ mean + ridge
        step = np.linalg.solve(bend, gradient)
        beta = beta + step
        if np.abs(step).max() < 1e-5:
            break
    return beta


def fit_hit(columns: np.ndarray, ratio: np.ndarray, weight: np.ndarray, rounds: int = 25) -> np.ndarray:
    """当たった組の「払戻 ÷ 確定オッズの見込み」の平均を、exp(足し算) で当てる（ガンマ回帰）。"""
    beta = np.zeros(columns.shape[1])
    ridge = np.diag(np.r_[0.01, np.full(columns.shape[1] - 1, HIT_RIDGE)])
    ratio = np.clip(ratio, 0.02, 8.0)
    for _ in range(rounds):
        side = ratio * np.exp(-(columns @ beta))
        gradient = columns.T @ (weight * (side - 1.0)) - ridge @ beta
        bend = (columns * (weight * side)[:, None]).T @ columns + ridge
        beta = beta + np.clip(np.linalg.solve(bend, gradient), -0.5, 0.5)
    return beta


def learn(ticket: str, table: pd.DataFrame, x: np.ndarray, deck: pool_deck.Deck, use: features.Board, mine: np.ndarray, until: str) -> dict | None:
    """馬連の無いレース用の係数（全部のレースで、馬連の材料を 0 にして学ぶ）と、馬連のあるレースだけで学んだ係数。"""
    usable = np.zeros(len(deck.date), dtype=bool)
    usable[np.unique(table["race"])] = True
    usable &= deck.date < until
    if usable.sum() < FEWEST:
        return None
    model = learn_one(table, features.without_quinella(ticket, x), use, mine, usable, LIMIT.get(ticket))
    known = usable & use.has_quinella()
    if known.sum() >= FEWEST_QUINELLA:
        model["馬連あり"] = learn_one(table, x, use, mine, known, LIMIT.get(ticket))
    return model


def learn_one(table: pd.DataFrame, x: np.ndarray, use: features.Board, mine: np.ndarray, usable: np.ndarray, limit: int | None) -> dict:
    race, odds = table["race"].to_numpy(), table["odds"].to_numpy()
    chosen = np.flatnonzero(usable)
    if limit and len(chosen) > limit:
        first = chosen[mine[chosen]][-limit:]
        rest = chosen[~mine[chosen]][-(limit - len(first)):] if len(first) < limit else chosen[:0]
        chosen = np.sort(np.r_[first, rest])
    rows = np.flatnonzero(np.isin(race, chosen) & np.isfinite(odds))          # あとで取り消した組は、答えが無い
    number = np.searchsorted(chosen, race[rows])
    total = np.bincount(number, weights=1.0 / odds[rows], minlength=len(chosen))
    weight = np.where(mine, FOCUS if (~mine).any() else 1.0, 1.0)
    beta = fit_share(x[rows].astype(float), number, 1.0 / odds[rows] / total[number], weight[chosen])
    rate = [float(np.median(1.0 / total[use.paid[chosen] == paid])) if (use.paid[chosen] == paid).any() else float(np.median(1.0 / total)) for paid in (2, 3)]
    inside = np.flatnonzero(usable[race])          # 当たりの直しは、間引かずに全部のレースで
    share = pool_payout.score(x[inside], beta, race[inside], len(use.paid))
    paid = table["payout"].to_numpy()[inside]
    hits = paid > 0
    hat = np.maximum(np.array(rate)[use.paid[race[inside][hits]] - 2] / np.clip(share[hits], 1e-12, None), pool_payout.LOWEST)
    hit = fit_hit(pool_payout.hit_columns(np.log(hat), x[inside][hits].astype(float)), paid[hits] / hat, weight[race[inside][hits]])
    return {"weights": beta.tolist(), "rate": rate, "hit": hit.tolist(), "races": int(len(chosen)), "hits": int(hits.sum())}


def predict(ticket: str, table: pd.DataFrame, x: np.ndarray, use: features.Board, deck: pool_deck.Deck, mine: np.ndarray, fitted: dict[str, dict]) -> pd.DataFrame:
    """四半期ごとの係数で、対象のレースの見込みを出す。"""
    race = table["race"].to_numpy()
    name = np.array([pool_payout.quarter(date) for date in deck.date])[race]
    parts, known = [], use.has_quinella()
    for quarter, model in fitted.items():
        rows = np.flatnonzero((name == quarter) & mine[race])
        if len(rows):
            hat, payout = pool_payout.estimate(ticket, x[rows].astype(float), use.paid, known, model, race[rows])
            parts.append(table.iloc[rows][[*KEYS, "odds", "payout"]].assign(odds_hat=hat.astype(np.float32), payout_hat=payout.astype(np.float32)))
    out = pd.concat(parts, ignore_index=True)
    return out.assign(refund=money.refund_mask(out.assign(ticket=ticket), money.Book.read().refunds))


def main() -> None:
    common.lower_priority()
    target, minutes = sys.argv[1], int(sys.argv[2])
    started = time.perf_counter()
    deck, mine = deck_of(target, minutes)
    use = board_of(deck)
    print(f"{target} K{minutes}: {len(deck.race_id):,} レース（対象 {mine.sum():,}）・強さ {time.perf_counter() - started:.0f} 秒", flush=True)
    power, saved = pool_order.powers()[target], {quarter: {} for quarter in QUARTERS}
    for ticket in base.TICKETS:
        if ticket == "枠単" and target in (base.BANEI, base.KOCHI_FINAL):
            continue
        table = combos(ticket, deck, target)
        if ticket in LIMIT and (~mine).any() and target == base.GRADED:          # 足しの南関東は、新しい分だけで足りる
            table = table[mine[table["race"].to_numpy()] | (table["race"].to_numpy() % 4 == 0)].reset_index(drop=True)
        x = design(ticket, table, use, power)
        fitted = {}
        for quarter in QUARTERS:
            model = learn(ticket, table, x, deck, use, mine, quarter)
            if model is not None:
                fitted[quarter] = model
                saved[quarter][ticket] = model
        predict(ticket, table, x, use, deck, mine, fitted).to_parquet(pool_paths.DATA / f"payout-{target}-K{minutes}-{ticket}.parquet", index=False, compression="zstd")
        last = fitted[QUARTERS[-1]]
        print(f"{ticket}: {len(table):,} 組・係数 " + "・".join(f"{name} {value:+.2f}" for name, value in zip(features.names(ticket), last["weights"])) + "｜直し " + " ".join(f"{value:+.3f}" for value in last["hit"]) + f"（{time.perf_counter() - started:.0f} 秒）", flush=True)
        pool_payout.model_path(target, minutes).write_text(json.dumps({quarter: models for quarter, models in saved.items() if models}, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
