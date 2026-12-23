import numpy as np

from tsbench import commands as C

DAY = 86400.0


def test_daily_command_is_not_unusual_and_a_new_one_is():
    t = 100 * DAY + 3600
    T = {"daily": np.arange(100) * DAY + 3500, "new": np.array([t - 60])}
    T["daily"] = np.append(T["daily"], t - 100)
    s = C.surprise(T, [t], 300)
    assert s[0, 0] == 0 and s[0, 1] == np.log(C.N_DAYS + 1)


def test_the_future_does_not_change_the_answer():
    t = 50 * DAY
    a = {"x": np.array([t - 10.0])}
    b = {"x": np.array([t - 10.0, t + 5.0, t + DAY - 10])}
    assert np.array_equal(C.surprise(a, [t], 300), C.surprise(b, [t], 300))


def test_similarity():
    S = np.array([[3.0, 0, 0], [3.0, 0, 0], [0, 2.0, 0], [0, 0, 0]])
    past = np.tril(np.ones((4, 4), bool), -1)
    q = C.similarity(S, past)
    assert q[1, 0] == 1 and q[2, 0] == 0 and q[3, 0] == 0 and np.isnan(q[0, 1])
