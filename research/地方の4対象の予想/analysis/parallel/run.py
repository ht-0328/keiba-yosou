"""並行記録を、新しい日の分まで進める（本番の通知・購入・元DB には触れない。馬券は買わない・投稿もしない）。

    uv run python "research/地方の4対象の予想/analysis/parallel/run.py"                        # 今日までのレースを記録する（今日の通知が終わったあとに流す）
    uv run python "research/地方の4対象の予想/analysis/parallel/run.py" 2026-12-30            # 12/29 までのレースを記録する
    uv run python "research/地方の4対象の予想/analysis/parallel/run.py" --from p05            # その段から続ける
    uv run python "research/地方の4対象の予想/analysis/parallel/run.py" --fetch --go --wait 90 --log --after   # 毎晩の自動の起動の形（run_nightly.bat）

- --fetch: 足りない発走前のオッズを、その場で取る。--go: 取れなかった分を残して進む。--wait <分>: 通知や取り込みが終わるのを、その分数まで待つ。
- --log: 画面に出す代わりに、並行記録/logs/run-<始めた日時>.log へ書く（各段の出力も同じファイルへ行く）。
- --after: 並行記録が完了したあとに、券種の担当の3つの段（pools/c18・c19・c20。引数なし）を流し、鍵を返してから、ばんえいのこれからの確かめ（banei/n32_later）を流す。どれかが失敗しても、並行記録の結果は「完了」のまま（失敗は記録に残る）。
- 届いた分の版の段（arrived_find・arrived_decide）は、失敗しても飛ばして続ける（決めた方式の記録を止めない。次の回がやり直す）。
- 毎日でも、週に1回まとめてでも、同じ買い目になる（オッズは発表の時刻で切り、成績は前の日までを使うため）。流さなかった日の分は、次の回がまとめて記録する。
- 段は順に別のプロセスで動かす。どこかで止まったら、その理由を出して終わる。直してから --from で続ける。
- 通知か取り込みが動いていて元DB を写せないときは、何もせずに終わる（失敗にしない）。
- 流した結果（完了・見送り・失敗と、止まった段）は、並行記録/実行の記録.csv に1行ずつ残る。
- 通知が動いている間に流すときは、見張り（前の研究の gate.py）を先に起動しておく。どの段も一覧に自分を載せるので、通知の計算の間は一時停止する。
"""

from __future__ import annotations

import csv
import msvcrt
import os
import re
import subprocess
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import places
import base

STEPS = ("p01_prepare", "p02_copy_db", "p03_extract", "p04_missing_odds", "p05_facts", "p06_abilities", "p07_fragments", "p08_snapshots",
         "decide_graded", "decide_kochi", "decide_banei", "decide_south", "arrived_find", "arrived_decide", "decide_current", "p09_compare", "p10_ledger", "p11_report")
#: 失敗しても飛ばして続ける段（届いた分の版。決めた方式の記録を止めない）。
OPTIONAL = ("arrived_find", "arrived_decide")
#: 並行記録のあとに流す段（--after。analysis からの場所）。鍵を持ったまま流す券種の担当の段と、鍵を返してから流す段（並行記録が動いていないことを、自分で確かめてから読む道具）。
AFTER = ("pools/c18_record_coverage", "pools/c19_live_vs_estimate", "pools/c20_ledger_odds")
UNLOCKED = ("banei/n32_later",)
#: 段ごとの、run.py の引数のうち渡すもの（値を取る引数は、名前のあとの1語も渡す）。
FLAGS = {"p04_missing_odds": ("--go", "--fetch")}
VALUES = {"p02_copy_db": ("--wait",)}
#: 元DB を写す段が「通知か取り込みが動いている」で終わったときの終了コード（p02_copy_db.BUSY_CODE と同じ値）。
BUSY_STEP, BUSY_CODE = "p02_copy_db", 3
RECORD, LOCK, LOGS = places.OUT / "実行の記録.csv", places.OUT / "実行中.lock", places.OUT / "logs"
DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
DONE, SKIPPED, FAILED, RUNNING, AFTER_FAILED = "完了", "見送り", "失敗", "ほかの回が動いている", "あとの段の失敗"


def chosen(words: list[str]) -> tuple[str, ...]:
    """``--from p05`` のように書いた段からあと。"""
    if "--from" not in words:
        return STEPS
    name = words[words.index("--from") + 1]
    at = next((index for index, step in enumerate(STEPS) if step.startswith(name)), None)
    if at is None:
        raise SystemExit(f"その段はありません: {name}（{'・'.join(STEPS)}）")
    return STEPS[at:]


def end_of(words: list[str], today: date) -> str:
    """終わりの日の次の日。省くと明日（今日のレースまで）。"""
    tomorrow = today + timedelta(days=1)
    given = [word for word in words if DAY.fullmatch(word)]
    end = date.fromisoformat(given[0]).isoformat() if given else tomorrow.isoformat()
    if not places.START < end <= tomorrow.isoformat():
        raise SystemExit(f"{places.START} より後で、明日（{tomorrow}）までの日を渡してください: {end}")
    return end


def extra(step: str, words: list[str]) -> list[str]:
    """その段に渡す引数。"""
    flags = [word for word in FLAGS.get(step, ()) if word in words]
    values = [part for word in VALUES.get(step, ()) if word in words for part in words[words.index(word):words.index(word) + 2]]
    return flags + values


def only_one(path: Path):
    """同時に2回流さないための鍵（取れなければ None。プロセスが終われば、Windows が外す）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    try:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        handle.close()
        return None
    return handle


def note(started: datetime, end: str, outcome: str, step: str, path: Path = RECORD) -> None:
    """流した結果を1行残す（始めた時刻・終わりの日の次の日・結果・止まった段・かかった秒）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = not path.exists()
    with path.open("a", newline="", encoding="utf-8-sig" if fresh else "utf-8") as handle:
        writer = csv.writer(handle)
        if fresh:
            writer.writerow(["始めた時刻", "終わりの日の次の日", "結果", "止まった段", "秒"])
        writer.writerow([f"{started:%Y-%m-%d %H:%M:%S}", end, outcome, step, f"{(datetime.now() - started).total_seconds():.0f}"])


def log_file(started: datetime, folder: Path = LOGS):
    """この回の出力を書くファイル（--log のとき）。"""
    folder.mkdir(parents=True, exist_ok=True)
    return (folder / f"run-{started:%Y-%m-%d-%H%M%S}.log").open("a", encoding="utf-8")


def after(out=None, steps: tuple[str, ...] = AFTER, root: Path = places.HERE.parent) -> list[str]:
    """並行記録のあとに流す段を順に流して、失敗した段の名前を返す。並行記録の環境変数は渡さない（研究の置き場に書く段のため）。"""
    env = {name: value for name, value in os.environ.items() if name != "LOCAL4_PARALLEL"} | {"PYTHONUTF8": "1", "OMP_NUM_THREADS": "4"}
    failed = []
    for place in steps:
        step, started = Path(place).name, time.perf_counter()
        print(f"== あとの段 {step}（{datetime.now():%H:%M:%S}）", flush=True)
        done = subprocess.run([sys.executable, "-u", "-W", "ignore", str(root / f"{place}.py")], env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT if out else None)
        failed += [step] if done.returncode else []
        print(f"   {time.perf_counter() - started:.0f} 秒" + (f"・失敗（終了コード {done.returncode}）" if done.returncode else ""), flush=True)
    return failed


def run(words: list[str], end: str, out=None) -> tuple[str, str]:
    """段を順に流して、（結果, 止まった段）を返す。out を渡すと、各段の出力もそのファイルへ行く。飛ばして続けた段があれば、完了でも、止まった段に名前を入れる。"""
    env = os.environ | {"LOCAL4_PARALLEL": end, "PYTHONUTF8": "1", "OMP_NUM_THREADS": "4"}
    jumped = []
    for step in chosen(words):
        started = time.perf_counter()
        print(f"== {step}（{datetime.now():%H:%M:%S}）", flush=True)
        command = [sys.executable, "-u", "-W", "ignore", str(places.HERE / f"{step}.py"), *extra(step, words)]
        done = subprocess.run(command, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT if out else None)
        if done.returncode == BUSY_CODE and step == BUSY_STEP:
            return SKIPPED, step
        if done.returncode and step in OPTIONAL:
            print(f"{step} は失敗しました（終了コード {done.returncode}）。飛ばして続けます", flush=True)
            jumped.append(f"{step}（飛ばした）")
            continue
        if done.returncode:
            print(f"{step} で止まりました（終了コード {done.returncode}）", flush=True)
            return FAILED, step
        print(f"   {time.perf_counter() - started:.0f} 秒", flush=True)
    return DONE, "・".join(jumped)


def main() -> None:
    words, started = sys.argv[1:], datetime.now()
    out = log_file(started) if "--log" in words else None
    if out:
        sys.stdout = sys.stderr = out
    end = end_of(words, date.today())
    if base.PARALLEL_END:
        raise SystemExit("run.py は、環境変数 LOCAL4_PARALLEL を付けずに流してください（各段に run.py が渡す）")
    print(f"並行記録: {places.START}〜{end} の前日（始めた時刻 {started:%Y-%m-%d %H:%M:%S}）", flush=True)
    lock = only_one(LOCK)
    if lock is None:
        print("ほかの回が動いているので、何もしません", flush=True)
        note(started, end, RUNNING, "")
        return
    outcome, step = run(words, end, out)
    note(started, end, outcome, step)
    wanted = outcome == DONE and "--after" in words
    late = after(out) if wanted else []
    lock.close()
    late += after(out, UNLOCKED) if wanted else []
    if late:
        note(started, end, AFTER_FAILED, "・".join(late))
    print(f"結果: {outcome}{f'（{step}）' if step else ''}・{(datetime.now() - started).total_seconds():.0f} 秒", flush=True)
    sys.exit(1 if outcome == FAILED else 0)


if __name__ == "__main__":
    main()
