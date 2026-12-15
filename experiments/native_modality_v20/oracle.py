"""Offline R16 reference semantics. No model, VM or benchmark dependency."""


def checked(value):
    if not -(2**31) <= value < 2**31:
        raise OverflowError
    return value


def oracle(v, xs, s):
    """Integer result and resulting state. A trap leaves input and state intact."""
    start, stop, keep, term, join, side, post, save = v
    total = (0, s, 1)[start]
    other = 0
    try:
        for i, x in enumerate(xs):
            if (False, x == 0, x < 0, x == s)[stop]:
                break
            if not (True, x > 0, x < 0, x == s, x != 0)[keep]:
                continue
            # Compute in unbounded integers and check only the *chosen* operation.
            t = checked((x, 1, i, x*x, x-s)[term])
            total = checked((total+t, total-t, total*t)[join])
            other = checked(other + (0, total, 1)[side])
        r = checked(total + other)
        answer = checked((r, abs(r), r*r, max(r, s))[post])
        return answer, answer if save else s
    except OverflowError:
        return None, s
