from watermark.activity import ActivityWindow, sample_traffic


def test_rolling_boundary_repeated_photos_and_recovery():
    now = 0
    monitor = ActivityWindow(lambda: now)
    for _ in range(8):
        state = monitor.record("same")
    assert not state["alert"] and state["unique"] == 1
    now = 1
    for i in range(5):
        state = monitor.record(str(i))
    assert state["alert"] and state["first_alert"] == 13
    now = 60
    state = monitor.snapshot()
    assert not state["alert"] and (state["requests"], state["unique"]) == (5, 5)
    now = 61
    state = monitor.snapshot()
    assert (state["requests"], state["unique"], state["first_alert"]) == (0, 0, 13)


def test_replay_uses_the_same_rule_without_affecting_live_activity():
    live = ActivityWindow()
    before = live.record("my-photo")
    normal, suspicious, approved = sample_traffic()
    assert not normal["alert"]
    assert suspicious["alert"] and approved["alert"]
    assert suspicious["first_alert"] == approved["first_alert"] == 8
    assert suspicious["requests"] == approved["unique"] == 12
    assert sample_traffic() == [normal, suspicious, approved]
    assert not any(row["alert"] for row in sample_traffic(7))
    assert [row["alert"] for row in sample_traffic(8)] == [False, True, True]
    assert live.snapshot() == before
