"""高知ファイナルの本番の部品: これから走る1レースの判断を、決めた方式（kochi/strategy.decide）で作る。live/decide.py が呼ぶ。

道すじは並行記録（parallel/decide_kochi.py の「届いた分」の版）と同じ。違うのは、1レースだけを、結果の列も払戻も無いまま作るところ。
1. その日の事実表（kochi_day）: 朝の準備の写し＋その日の前のレースの結果＋このレースの出馬表（馬体重・馬場状態・取消・騎手変更の速報つき）。
2. 馬の材料の表（kochi_materials）: k01_table.py の表の、このレースの行。
3. 予想（kochi_models）: 最後の評価の初日より前で1回学んだモデルを当てる。発走前に学び直さない。
4. 判断: 買う時刻のオッズが届いていれば「通常」、届いていないか古ければ、材料から見込んだ売れ方で「代替」。どちらでも必ず買い目が出る。
通知に渡す馬の表には、締め切りの見立ての期待値（notice/close_value.py）を足す。通知の ◎ と単勝の狙い馬に使うだけで、買い目には使わない。
この値は、別のプロセス（aimed_kochi.py）が、判断と並べて作る。作れなかったとき・間に合わなかったとき・代替のときは足さない（通知は、狙い馬なしで出る）。
"""

from __future__ import annotations

import dataclasses
import json
import shutil
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import live_places

KOCHI_FOLDER = live_places.ANALYSIS / "kochi"
if str(KOCHI_FOLDER) not in sys.path:
    sys.path.insert(0, str(KOCHI_FOLDER))

import here  # noqa: E402
import backtest  # noqa: E402
import base  # noqa: E402
import close_value  # noqa: E402
import decision  # noqa: E402
import evaluate_final as last  # noqa: E402
import final_fit  # noqa: E402
import linear_model  # noqa: E402
import market  # noqa: E402
import money  # noqa: E402
import no_odds  # noqa: E402
import odds  # noqa: E402
import pandas as pd  # noqa: E402
import places  # noqa: E402
import sheet_kochi  # noqa: E402

import kochi_day  # noqa: E402
import kochi_materials  # noqa: E402
import kochi_models  # noqa: E402
from live_race import LiveRace  # noqa: E402
from material import Material  # noqa: E402

PERIOD = "最後"
#: 売れ方の指数のある、最後の年（それより後の年は、この年の値を使う。parallel/decide_kochi.py と同じ）。
LATEST_POWER_YEAR = 2026
#: その日の事実表のフォルダの名前の頭と、止められた判断の残りとみなして消すまでの秒。
FACTS_PREFIX, LEFTOVER_SECONDS = "facts-", 3600.0
#: 単勝の狙い馬の値を作るプログラムと、それを待つ上限（判断の始めからの秒。通知が判断を待つ上限の 180 秒より短くする）。記録での名前。
AIMED_SCRIPT, AIMED_SECONDS, AIMED_NOTE = live_places.HERE / "aimed_kochi.py", 120.0, "単勝の狙い馬の値"
Started = tuple[subprocess.Popen, Path]
#: 記録に残す値（decide が埋める。live/decide.py が JSON に書く）。
NOTES: dict = {}


def form_minutes() -> int:
    """使う形（発走の何分前の形か）。断面を読む所（live_odds.LiveOdds）が持つ名前から読む。差し替えていなければ、決めた方式の 14 分前。"""
    label = getattr(odds._raw, "_label", f"K{live_places.MODEL_MINUTES}")
    return int(label[1:])


def powers_of(minutes: int, year: int) -> dict[int, dict]:
    """売れ方の指数（年 → 券種 → 指数）。指数の無い年には、最後の年の値を入れる。"""
    powers = last.powers_of(minutes)
    return powers | {later: powers[LATEST_POWER_YEAR] for later in range(LATEST_POWER_YEAR + 1, year + 1)}


def seen_win(race_id: str, minutes: int) -> dict[int, float]:
    """買う時刻に見えている単勝オッズ（馬番 → オッズ）。届いていないか古いか、オッズのある馬が 5 頭に足りなければ空（判断は代替になる）。

    通常の判断が使う馬（market.finals）と同じ読み方にして、材料の表に残す馬をそろえる。
    """
    horses = market.runner_odds(minutes, PERIOD, allow_final=False)
    mine = horses[horses["race_id"] == race_id]
    return dict(zip(mine["horse_no"].astype(int), mine["win"].astype(float)))


def main_scores(models: kochi_models.KochiModels, table: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """本命の点数（買う時刻のオッズのある馬だけ。final_fit.Data.applied と同じ作り）。オッズが無ければ空の表。"""
    rows = market.finals(table, minutes, PERIOD, allow_final=False)
    if rows.empty:
        return pd.DataFrame(columns=["race_id", "horse_no", "s1", "s2", "s3"])
    ready = final_fit.with_bracket(linear_model.prepared(rows), final_fit.bracket_gap(market.runner_odds(minutes, PERIOD, allow_final=False)))
    return final_fit.scores(models.main, ready)


def spare_scores(models: kochi_models.KochiModels, rows: pd.DataFrame) -> pd.DataFrame:
    """代替の点数（evaluate_final.spare_scores と同じ作り）。"""
    return no_odds.scores(models.crowd, models.spare, linear_model.prepared(rows.assign(lm=0.0, pop_now=0.0)))


def sold_like_before(book: money.Book, race_id: str) -> pd.DataFrame:
    """発売の有無がまだ分からないレースに、いちばん近い前の高知ファイナルの発売の有無を当てた表。"""
    finals = set(odds.races(here.TARGET, PERIOD)["race_id"])
    known = book.sold[book.sold["race_id"].isin(finals) & (book.sold["race_id"] < race_id)]
    if known.empty:
        raise LookupError(f"{race_id}: 発売の有無が分からず、前の高知ファイナルの記録も無い")
    before = known[known["race_id"] == known["race_id"].max()]
    return pd.concat([book.sold[book.sold["race_id"] != race_id], before.assign(race_id=race_id)], ignore_index=True)


@contextmanager
def book_with_sold(race_id: str) -> Iterator[None]:
    """精算の帳簿（money.Book.read）を1回だけ読み、このレースの発売の有無を必ず持つようにする。元DB に発売の見出しがまだ無いときだけ、前の高知ファイナルと同じとみなす。"""
    book = money.Book.read()
    known = book.sold[(book.sold["race_id"] == race_id) & (book.sold["sold"] == 1)]
    NOTES["発売の有無"] = "元DB のオッズの見出し" if len(known) else "前の高知ファイナルと同じとみなした（元DB にまだ無い）"
    ready = book if len(known) else money.Book(book.payouts, book.refunds, sold_like_before(book, race_id))
    original = money.Book.__dict__["read"]
    money.Book.read = classmethod(lambda cls: ready)          # 帳簿を読むのに数秒かかるので、判断の間は読み直さない
    try:
        yield
    finally:
        money.Book.read = original


def reason_of(race: LiveRace, fallback: bool) -> str:
    """代替になった理由（通常なら空）。"""
    if not fallback:
        return ""
    if race.arrival is None:
        return "買う時刻に、オッズの発表が届いていない"
    return f"届いている発表が古い（発走 {race.arrival.minutes_before} 分前の発表）か、オッズのある馬が 5 頭に足りない"


def sweep(root: Path, now: float, keep_seconds: float = LEFTOVER_SECONDS) -> None:
    """途中で止められた判断が残した、その日の事実表のフォルダを消す（1つ 100MB ほどある）。動いている最中かもしれない新しいものは残す。"""
    for folder in root.glob(f"*/{FACTS_PREFIX}*"):
        if folder.is_dir() and now - folder.stat().st_mtime > keep_seconds:
            shutil.rmtree(folder, ignore_errors=True)


def remove_if_empty(folder: Path) -> None:
    try:
        folder.rmdir()
    except OSError:          # ほかのファイルがある・ほかの判断が使っている
        pass


def table_of(race: LiveRace, minutes: int) -> pd.DataFrame:
    """このレースの馬の材料の表。その日の事実表のフォルダは、作り終えたら消す（大きいので残さない）。"""
    root: Path = places.WORK / "live" / here.TARGET
    sweep(root, time.time())
    folder = root / race.day / f"{FACTS_PREFIX}{race.race_id}-{time.time_ns()}"
    try:
        kochi_day.write(race, folder, NOTES)
        return kochi_materials.table_rows(folder, race.race_id, live_places.next_day(race.day), seen_win(race.race_id, minutes), NOTES)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
        remove_if_empty(folder.parent)


def buy_minutes() -> int:
    """買う時刻（発走の何分前か）。断面を読む所（live_odds.LiveOdds）が持つ、形の分との差から読む。"""
    return live_places.MODEL_MINUTES - getattr(odds._raw, "_shift", live_places.MODEL_MINUTES - live_places.BUY_MINUTES)


def start_aimed(race: LiveRace) -> Started | None:
    """単勝の狙い馬の値を作る別のプロセスを始める（判断と並べて動かす）。オッズの発表が届いていなければ始めない。"""
    if race.arrival is None:
        return None
    out = places.WORK / "live" / here.TARGET / f"aimed-{race.race_id}-{time.time_ns()}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-W", "ignore", str(AIMED_SCRIPT), race.race_id, "--at", str(race.arrival.at), "--buy", str(buy_minutes()), "--out", str(out)]
    return subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL), out


def aimed_values(started: Started | None, left: float) -> dict[int, float]:
    """別のプロセスが作った値（馬番 → 締め切りの見立ての期待値。決まりを満たさない馬は NaN）。``left`` 秒まで待つ。作れなかったら空で、理由を記録に残す。"""
    if started is None:
        NOTES[AIMED_NOTE] = "作らなかった（オッズの発表が届いていない）"
        return {}
    process, out = started
    try:
        process.wait(timeout=max(1.0, left))
        body = json.loads(out.read_text(encoding="utf-8"))
    except subprocess.TimeoutExpired:
        NOTES[AIMED_NOTE] = "間に合わなかった"
        return {}
    except (OSError, ValueError) as error:
        NOTES[AIMED_NOTE] = f"読めなかった（{type(error).__name__}）"
        return {}
    NOTES[AIMED_NOTE] = body.get("失敗") or body.get("記録")
    return {int(horse["horse_no"]): float("nan") if horse[close_value.COLUMN] is None else float(horse[close_value.COLUMN]) for horse in body.get("馬", [])}


def stop_aimed(started: Started | None) -> None:
    """別のプロセスを止めて、書いたファイルを消す（終わっていれば、消すだけ）。"""
    if started is None:
        return
    process, out = started
    if process.poll() is None:
        process.kill()
        process.wait()
    for path in out.parent.glob(f"{out.name}*"):
        path.unlink(missing_ok=True)


def with_aimed(material: Material, values: dict[int, float]) -> Material:
    """馬の表に、締め切りの見立ての期待値の列を足す。値が無ければ、そのまま。"""
    if not values:
        return material
    column = material.horses["horse_no"].astype(int).map(values).astype(float)
    return dataclasses.replace(material, horses=material.horses.assign(**{close_value.COLUMN: column}))


def decide(race: LiveRace) -> Material:
    NOTES.clear()
    begun, aimed = time.perf_counter(), start_aimed(race)
    try:
        material, fallback = decided(race)
        if fallback:
            NOTES[AIMED_NOTE] = "使わない（代替の判断。買う時刻のオッズが無いか古い）"
            return material
        return with_aimed(material, aimed_values(aimed, AIMED_SECONDS - (time.perf_counter() - begun)))
    finally:
        stop_aimed(aimed)


def decided(race: LiveRace) -> tuple[Material, bool]:
    """（決めた方式の判断と材料, 代替の判断か）。"""
    started, minutes = time.perf_counter(), form_minutes()
    table = table_of(race, minutes)
    seconds = {"材料の表": round(time.perf_counter() - started, 1)}
    marked = time.perf_counter()
    models, learned = kochi_models.ready(minutes)
    seconds["モデル"] = round(time.perf_counter() - marked, 1)
    marked = time.perf_counter()
    rows = last.seen_horses(table, minutes, PERIOD)
    with book_with_sold(race.race_id):
        board = backtest.board(minutes, PERIOD, rows, main_scores(models, table, minutes), spare_scores(models, rows), powers_of(minutes, int(race.race_id[:4])))
    made: list[decision.Decision] = backtest.decided(board)
    if len(made) != 1:
        raise LookupError(f"{race.race_id}: 判断を作れなかった（馬の表 {len(rows)} 行・判断 {len(made)} 個）")
    view, fallback = board.views[0]
    seconds["判断"] = round(time.perf_counter() - marked, 1)
    NOTES.update({"形": f"K{minutes}", "モデル": kochi_models.file_of(minutes).name, "モデルを学んだ材料の表": models.table, "モデルを学んだ時刻": models.made, "モデルをその場で学んだ": learned,
                  "馬の表の行": len(rows), "代替の理由": reason_of(race, fallback), "秒": seconds})
    return sheet_kochi.material(view, made[0], fallback), fallback
