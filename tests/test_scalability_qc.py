from repro.experiments import scalability as sc


def test_pmset_log_parser_keeps_only_sleep_wake_events():
    lines = [
        "2026-09-30 21:44:24 +0530 DarkWake            \tDarkWake from Deep Idle [CDNP] : due to smc",
        "2026-09-30 21:44:30 +0530 Sleep               \tEntering Sleep state due to 'Maintenance Sleep'",
        "2026-09-30 21:44:31 +0530 Wake Requests       \t[*process=dasd request=SleepService]",
        "2026-09-30 21:50:39 +0530 Wake                \tWake from Deep Idle [CDNVA] : due to lid",
        "2026-09-30 21:50:40 +0530 Assertions          \tPID 1 Created PreventUserIdleSystemSleep",
    ]
    kinds = [m.group(2) for m in map(sc._PMLOG.match, lines) if m]
    assert kinds == ["DarkWake", "Sleep", "Wake"]


def test_counterbalanced_order_reverses_odd_reps():
    m = ["node2vec", "deepwalk"]
    assert sc.method_order(m, 0, "counterbalanced") == m
    assert sc.method_order(m, 1, "counterbalanced") == m[::-1]
    assert sc.method_order(m, 1, None) == m


def test_same_seed_same_graph_for_every_method():
    a, b, c = sc.erdos_renyi(3000, 10, 1000), sc.erdos_renyi(3000, 10, 1000), sc.erdos_renyi(3000, 10, 1001)
    assert sc.graph_checksum(a) == sc.graph_checksum(b) != sc.graph_checksum(c)
    assert a.nnz // 2 == 15000
