"""改善の候補を読んで、決めた方式と同じ入力から、別の方式の名前で記録する。

対象の担当は、対象のフォルダの candidates_live.py に ``CANDIDATES = {方式の名前: 判断を作る関数}`` を置く。関数は、parallel/decide_<対象>.py の decided と
同じ引数を受け取り、（判断の一覧, 作れなかったレース → 理由）を返す（docs/並行記録の使い方.md）。

- 候補は対象ごとに LIMIT つまで。名前は、決めた方式・今の方式・前からある候補と重ねない。
- 候補が失敗しても（読み込めない・例外・決まりに合わない判断）、決めた方式の記録は止めない。失敗は 作業/候補の失敗.json に残し、成績の表に出す。
"""

from __future__ import annotations

import importlib.util
import json
from collections.abc import Callable, Collection, Mapping
from pathlib import Path

import places
import base
import decision
import record_files

FILE, LIMIT = "candidates_live.py", 3
FAILURES = places.WORK / "候補の失敗.json"
FORBIDDEN = set('\\/:*?"<>|,\n\r\t')
LONGEST = 40


def name_problem(name: object, taken: Collection[str]) -> str:
    if not isinstance(name, str) or not name.strip() or len(name) > LONGEST or FORBIDDEN & set(name):
        return "方式の名前に使えない文字があるか、長すぎる"
    return "同じ名前の方式がもうある" if name in taken else ""


def read(folder: Path) -> dict:
    """候補のファイルの CANDIDATES。対象ごとに別の名前で読み込む（どの対象のファイルも同じ名前のため）。"""
    spec = importlib.util.spec_from_file_location(f"candidates_live_{folder.name}", folder / FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return dict(module.CANDIDATES)


def load(folder: Path, taken: Collection[str]) -> tuple[dict[str, Callable], dict[str, str]]:
    """（方式の名前 → 関数, 使えなかった候補 → 理由）。ファイルが無ければ、どちらも空。"""
    if not (folder / FILE).exists():
        return {}, {}
    try:
        found = read(folder)
    except Exception as error:          # 候補のファイルの誤りで、決めた方式の記録を止めない
        return {}, {FILE: f"読み込めない: {error!r}"}
    good, bad = {}, {}
    for name, function in found.items():
        problem = name_problem(name, [*taken, *good]) or ("" if callable(function) else "関数でない") or (f"候補は {LIMIT} つまで" if len(good) >= LIMIT else "")
        if problem:
            bad[str(name)] = problem
            continue
        good[name] = function
    return good, bad


def bad_bet(bet: object) -> bool:
    try:
        ticket, a, b, c, yen = bet
        numbers = [int(a), int(b), int(c), int(yen)]
    except (TypeError, ValueError):
        return True
    return ticket not in base.TICKETS or numbers[0] <= 0 or min(numbers) < 0 or numbers[3] <= 0 or numbers[3] % 100 != 0


def output_problems(target: str, made: object, missing: object) -> list[str]:
    """候補の返したものが、記録できる形でない理由（空なら記録できる）。"""
    if not isinstance(made, list) or not all(isinstance(one, decision.Decision) for one in made):
        return ["判断の一覧（decision.Decision の並び）を返していない"]
    if not isinstance(missing, (Mapping, set, frozenset)):
        return ["作れなかったレース（race_id → 理由）を返していない"]
    races, found = [one.race_id for one in made], []
    if len(races) != len(set(races)):
        found.append("同じレースの判断が2つある")
    if any(one.target != target for one in made):
        found.append("ほかの対象の判断が混ざっている")
    if target in base.ALWAYS and any(one.kind == decision.SKIP for one in made):
        found.append("必ず買い目を出す対象なのに、見送りのレースがある")
    if any((one.kind == decision.SKIP) == bool(one.bets) for one in made):
        found.append("見送りなのに買い目がある、または買うのに買い目が無い")
    if any(bad_bet(bet) for one in made for bet in one.bets):
        found.append("買い目の形がおかしい（券種・番号・100 円単位の金額）")
    return found


def reasons(missing: Mapping[str, str] | Collection[str]) -> dict[str, str]:
    return dict(missing) if isinstance(missing, Mapping) else dict.fromkeys(missing, record_files.NO_REASON)


def record(target: str, minutes: int, methods: Mapping[str, Callable], args: tuple, save: Callable | None = None) -> dict[str, str]:
    """候補を1つずつ動かして記録する。失敗した候補 → 理由 を返す。``save`` は記録の書き方（省くと record_files.save。届いた分の版は、名前と分前を替えて書く）。"""
    failed = {}
    for name, function in methods.items():
        try:
            made, missing = function(minutes, *args)
            wrong = output_problems(target, made, missing)
        except Exception as error:      # 候補の誤りで、決めた方式の記録を止めない
            failed[name] = f"{minutes}分前: {error!r}"
            continue
        if wrong:
            failed[name] = f"{minutes}分前: " + "・".join(wrong)
            continue
        (save or record_files.save)(name, target, minutes, made, reasons(missing))
    return failed


def note(target: str, failed: Mapping[str, str], path: Path = FAILURES) -> None:
    """その対象の失敗を書き直す（前の回の分は消す）。"""
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    saved = {key: value for key, value in saved.items() if key != target} | ({target: dict(failed)} if failed else {})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    for name, reason in failed.items():
        print(f"候補の失敗・{target}・{name}: {reason}", flush=True)
