"""SwiGLU CPU counterexample. Python 3.9+, standard library only.

Run python check_fusion.py or python check_fusion.py --json.
This injects a wrong address calculation. It does not simulate a device runtime.
"""
import argparse
import itertools
import json
import math


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def value(gate, up):
    return gate * sigmoid(gate) * up


def fixture(tokens, width, constant):
    return [
        2.0 if constant else (-1 + 4*t - j/16 if is_up else 1 + t + j/16)
        for t in range(tokens) for is_up in (False, True) for j in range(width)
    ]


def reference(x, width):
    """Logical formulation, with no dependency on the candidate indexing."""
    out = []
    for start in range(0, len(x), 2 * width):
        row = x[start:start + 2*width]
        out.extend(value(g, u) for g, u in zip(row[:width], row[width:]))
    return out


def candidate(x, width, mode):
    """Return results and the original X coordinates used by the candidate."""
    tokens = len(x) // (2 * width)
    ids = list(range(len(x)))
    if mode == "copy":
        # Materialize both views. Keep source indices for the pullback.
        gates, ups = [], []
        for t in range(tokens):
            a = t * 2 * width
            gates.extend(ids[a:a + width])
            ups.extend(ids[a + width:a + 2*width])
    else:
        gates, ups = ids, ids[width:]
    pitch = 2 * width if mode == "stride" else width
    out, reads = [], []
    for t in range(tokens):
        for j in range(width):
            offset = t * pitch + j
            g, u = gates[offset], ups[offset]
            reads.append((g, u))
            out.append(value(x[g], x[u]))
    return out, reads


def pullback(x, reads, upstream):
    """Derivative of exactly the executed graph, including any bad reads."""
    dx = [0.0] * len(x)
    for (g, u), dy in zip(reads, upstream):
        p = sigmoid(x[g])
        dx[g] += dy * x[u] * p * (1 + x[g] * (1 - p))
        dx[u] += dy * x[g] * p
    return dx


def run(tokens, width, mode, constant):
    x = fixture(tokens, width, constant)
    expected = reference(x, width)
    actual, reads = candidate(x, width, mode)
    probe = width if tokens > 1 else 0
    upstream = [float(i == probe) for i in range(len(actual))]
    dx = pullback(x, reads, upstream)
    # Check the derivative independently, once against each function.
    # A self-consistent derivative of the wrong function can pass this check.
    ref_dx, numerical = [], []
    h = 1e-5
    for i in range(len(x)):
        lo, hi = x.copy(), x.copy()
        lo[i] -= h
        hi[i] += h
        ref_dx.append((reference(hi, width)[probe] - reference(lo, width)[probe]) / (2*h))
        left = candidate(lo, width, mode)[0][probe]
        right = candidate(hi, width, mode)[0][probe]
        numerical.append((right - left) / (2*h))

    def distance(a, b):
        return max(abs(p - q) for p, q in zip(a, b))

    changed = x.copy()
    changed[width] += 2.0
    delta = candidate(changed, width, mode)[0][probe] - actual[probe]
    error = distance(expected, actual)
    bad = tokens > 1 and mode == "flat"
    self_error = distance(dx, numerical)
    ref_error = distance(dx, ref_dx)
    assert self_error < 1e-8
    assert (ref_error > 1e-8) == bad
    assert (error > 1e-8) == (bad and not constant)
    if tokens > 1:
        assert reference(changed, width)[probe] == expected[probe]
        assert (abs(delta) > 1e-8) == bad
        assert (abs(dx[width]) > 1e-8) == bad
        if bad and not constant:
            assert math.isclose(delta, 2.0, abs_tol=1e-12)
    return dict(tokens=tokens, width=width, mode=mode, constant=constant,
                reference=expected[probe], actual=actual[probe], reads=reads[probe],
                max_error=error, delta=delta if tokens > 1 else None,
                leak=dx[width] if tokens > 1 else None, self_error=self_error, ref_error=ref_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit all cases")
    args = parser.parse_args()
    rows = [run(*case) for case in itertools.product(
        (1, 2, 4), (7, 8, 9), ("flat", "copy", "stride"), (False, True)
    )]
    if args.json:
        print(json.dumps(rows))
        return
    for row in rows:
        if row["tokens"] == 2 and row["width"] == 8:
            print("{mode:6} constant={constant!s:5} reads={reads} "
                  "ref={reference:+.6f} y={actual:+.6f} "
                  "delta={delta:+.6f} dU0={leak:+.6f}".format(**row))
    print(f"{len(rows)} cases checked; "
          f"max self finite-difference error {max(r['self_error'] for r in rows):.3e}")
    print("All expected failures detected. CPU only, no accelerator measurements.")


if __name__ == "__main__":
    main()
