import json
import sys

from pipeline import p3_anchor


def test_query_block_cannot_supply_its_own_memory(tmp_path, monkeypatch):
    messages = [
        {"turn": turn, "text": text, "kind": "human", "who": "A"}
        for turn, text in enumerate(["去上海", "预算两千", "帮我规划"], 1)
    ]
    candidate = {
        "turn": 4, "query": "预算两千\n帮我规划", "block_turns": [2, 3],
        "src_turn": 3, "route": "RT1", "grounding": {"v": "强"},
    }
    anchors = [
        {"turn": m["turn"], "fact": m["text"], "evidence_span": m["text"]}
        for m in messages
    ]
    (tmp_path / "candidates.jsonl").write_text(json.dumps(candidate) + "\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["p3_anchor.py", "test", "--workers", "1"])
    monkeypatch.setattr(p3_anchor, "rundir", lambda gid: str(tmp_path))
    monkeypatch.setattr(p3_anchor, "load_msgs", lambda d: messages)
    monkeypatch.setattr(p3_anchor, "render_examples", lambda *a, **kw: "")
    monkeypatch.setattr(p3_anchor, "chat_json", lambda *a, **kw: {"anchors": anchors})
    p3_anchor.main()
    row = json.loads((tmp_path / "anchors.jsonl").read_text(encoding="utf-8"))
    assert [a["turn"] for a in row["anchors"]] == [1]
    assert [a["turn"] for a in row["anchors_rejected"]] == [2, 3]
