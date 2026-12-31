from pipeline.ingest import build_segments


def test_fall_back_does_not_hide_a_session_gap():
    messages = [
        {"turn": 1, "ts": "2026-11-01T01:45:00-04:00"},
        {"turn": 2, "ts": "2026-11-01T01:20:00-05:00"},
    ]
    assert [s["n"] for s in build_segments(messages, gap_min=30)] == [1, 1]


def test_equivalent_timestamps_do_not_start_new_sessions():
    messages = [
        {"turn": 1, "ts": "2026-02-03T00:00:00Z"},
        {"turn": 2, "ts": "2026-02-03T08:00:00+08:00"},
        {"turn": 3, "ts": "2026-02-03T08:30:00+08:00"},
    ]
    assert [s["n"] for s in build_segments(messages, gap_min=30)] == [3]
