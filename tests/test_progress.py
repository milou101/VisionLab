from server.progress import Tracker


class Clock:
    def __init__(self): self.t = 1000.0
    def __call__(self): return self.t


def make():
    c = Clock()
    return c, Tracker([("scan", "Scan", 70, "images"), ("agent", "Agent", 30, "steps")], clock=c)


def test_rate_and_eta_come_from_measured_completions():
    c, t = make()
    t.start("scan", total=1000)
    for i in range(1, 101):                    # 100 images in 5 s -> 20 img/s
        c.t += 0.05
        t.update("scan", i, bytes_done=i * 500_000)
    snap = t.snapshot()
    assert snap["rate"] == 20.0 and snap["rate_unit"] == "images/s"
    assert snap["eta_seconds"] == 45.0                       # 900 remaining / 20 per second
    assert snap["mb_per_second"] == 10.0
    assert snap["overall_percent"] == 7.0                    # 70 weight * 10% / 100


def test_eta_tracks_speed_changes_and_is_none_before_enough_data():
    c, t = make()
    t.start("scan", total=100)
    assert t.snapshot()["eta_seconds"] is None and t.snapshot()["rate"] is None
    c.t += 0.2; t.update("scan", 10)
    assert t.snapshot()["eta_seconds"] is None               # < 1 s of history: no fabricated estimate
    for i in range(11, 31):                                  # fast: 20 in 2 s
        c.t += 0.1; t.update("scan", i)
    fast = t.snapshot()["eta_seconds"]
    for i in range(31, 41):                                  # then slow: 10 in 20 s
        c.t += 2.0; t.update("scan", i)
    slow = t.snapshot()["eta_seconds"]
    assert slow > fast * 3


def test_stage_flow_buckets_and_events():
    c, t = make()
    t.start("scan", total=10)
    for i in range(10):
        c.t += 0.5
        t.update("scan", i + 1, current=f"f{i}.png", unreadable=1 if i >= 3 else 0,
                 bucket=(i, "corrupted" if i == 3 else "ok"))
    t.finish("scan"); t.start("agent")
    t.log("info", "hello", "scan"); t.log("warning", "careful")
    s = t.snapshot()
    assert [x["status"] for x in s["stages"]] == ["done", "active"]
    assert s["current"] == "f9.png" and s["unreadable"] == 1
    assert [e["message"] for e in t.snapshot(since=1)["events"]] == ["careful"]
    assert t.snapshot()["event_cursor"] == 2


def test_bucket_counts_match_real_completions():
    c, t = make()
    t.start("scan", total=1000)
    for i in range(500):
        t.update("scan", i + 1, bucket=(i, "corrupted" if i % 100 == 0 else "ok"))
    b = t.snapshot()["buckets"]
    assert len(b) == 240 and sum(x[0] for x in b) == 500 and sum(x[1] for x in b) == 5
