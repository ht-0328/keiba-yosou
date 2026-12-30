"""BaneiTrifecta（ばんえいの予想の3連単の推奨買目を、4対象の通知に添える）のテスト。馬と数字は架空。"""

from __future__ import annotations

import json
from pathlib import Path

from 発走前の通知.banei_forecast_store import BaneiForecastStore
from 発走前の通知.banei_race_card import NO_PICKS, NOTES
from 発走前の通知.banei_trifecta import LABEL, MISSING, BaneiTrifecta
from 発走前の通知.bet_footer import BetFooter
from 発走前の通知.local4_message import Local4Message
from 発走前の通知.local4_store import Local4Store
from 発走前の通知.race_notice import RaceNotice

_BANEI = "2026122983190501"
_SOUTH = "2026122944140409"
_PICKS = [{"order": [8, 1, 7], "probability": 0.02, "gap": 2.4, "strong": True}, {"order": [8, 1, 3], "probability": 0.03, "gap": 1.6, "strong": False},
          {"order": [1, 8, 7], "probability": 0.02, "gap": 1.5, "strong": False}]
_FOOTER = BetFooter("買い目", ("馬連: 1-3 100円",), "合計 1点 100円", ("馬連の根拠",))


class _Inner:
    def build(self, rid: str) -> RaceNotice:
        return RaceNotice(f"これまで {rid}")


def _forecast(store: BaneiForecastStore, rid: str, text: str) -> None:
    store.path(rid).parent.mkdir(parents=True, exist_ok=True)
    store.path(rid).write_text(text, encoding="utf-8")


def _trifecta(tmp_path: Path, picks: list | None = None) -> BaneiTrifecta:
    store = BaneiForecastStore(tmp_path / "ばんえい")
    if picks is not None:
        _forecast(store, _BANEI, json.dumps({"picks": picks}))
    return BaneiTrifecta(store)


def test_文に_3連単の行を1着の馬ごとに足す(tmp_path: Path) -> None:
    lines = _trifecta(tmp_path, _PICKS).text(_BANEI)
    assert lines[0] == f"{LABEL}: 3点 300円（1点 100円）"
    assert lines[1:3] == ["- 3連単 ★8→1→7・8→1→3", "- 3連単 1→8→7"]
    assert lines[3:] == [f"- （{note}）" for note in NOTES]


def test_画像の買い目の欄に_3連単の行と金額と説明を足す(tmp_path: Path) -> None:
    footer = _trifecta(tmp_path, _PICKS).footer(_BANEI, _FOOTER)
    assert footer.lines == ("馬連: 1-3 100円", "3連単 ★8→1→7・8→1→3", "3連単 1→8→7")
    assert footer.total == f"合計 1点 100円 ＋ {LABEL} 3点 300円（1点 100円）"
    assert footer.notes == ("馬連の根拠", *(f"3連単: {note}" for note in NOTES)) and footer.label == "買い目"


def test_決めた方式が見送りのレースにも_3連単を出す(tmp_path: Path) -> None:
    footer = _trifecta(tmp_path, _PICKS).footer(_BANEI, BetFooter("買い目", notes=("見送りの理由",)))
    assert not footer.none and footer.lines == ("3連単 ★8→1→7・8→1→3", "3連単 1→8→7")
    assert footer.total == f"{LABEL} 3点 300円（1点 100円）" and footer.notes[0] == "見送りの理由"


def test_買う組が無ければ_なしと理由(tmp_path: Path) -> None:
    trifecta = _trifecta(tmp_path, [])
    assert trifecta.text(_BANEI) == [f"{LABEL}: なし（{NO_PICKS}）"]
    assert trifecta.footer(_BANEI, _FOOTER) == BetFooter("買い目", _FOOTER.lines, _FOOTER.total, ("馬連の根拠", f"{LABEL}: なし（{NO_PICKS}）"))


def test_予想の記録が無いか読めなければ_作れなかったと出す(tmp_path: Path) -> None:
    missing = _trifecta(tmp_path)
    assert missing.text(_BANEI) == [f"{LABEL}: {MISSING}"] and missing.footer(_BANEI, _FOOTER).notes[-1] == f"{LABEL}: {MISSING}"
    store = BaneiForecastStore(tmp_path / "ばんえい")
    for broken in ('{"picks": [', '{"runners": []}', '{"picks": [{"order": [8, 1, 7]}]}'):       # 書きかけ・組の項目なし・形の違う組
        _forecast(store, _BANEI, broken)
        assert BaneiTrifecta(store).text(_BANEI) == [f"{LABEL}: {MISSING}"]
        assert BaneiTrifecta(store).footer(_BANEI, _FOOTER).lines == _FOOTER.lines


def test_ばんえいでないレースには_何も足さない(tmp_path: Path) -> None:
    trifecta = _trifecta(tmp_path, _PICKS)
    assert trifecta.text(_SOUTH) == [] and trifecta.footer(_SOUTH, _FOOTER) is _FOOTER


def test_4対象の通知の文は_ばんえいだけ3連単を添える(tmp_path: Path) -> None:
    store = Local4Store(tmp_path / "地方4対象")
    for rid, target in ((_BANEI, "ばんえい"), (_SOUTH, "南関東")):
        store.path(rid).parent.mkdir(parents=True, exist_ok=True)
        store.path(rid).write_text(json.dumps({"対象": target, "文": "決めた方式の文"}, ensure_ascii=False), encoding="utf-8")
    message = Local4Message(_Inner(), store, trifecta=_trifecta(tmp_path, _PICKS), log=lambda text: None)
    assert message.build(_BANEI).text.splitlines()[:3] == ["決めた方式の文", f"{LABEL}: 3点 300円（1点 100円）", "- 3連単 ★8→1→7・8→1→3"]
    assert message.build(_SOUTH).text == "決めた方式の文"
    assert Local4Message(_Inner(), store, log=lambda text: None).build(_BANEI).text == "決めた方式の文"      # 部品を渡さなければ、これまでどおり
