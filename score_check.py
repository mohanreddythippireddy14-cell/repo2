"""Synthetic diagnostic based on the published Novartis evaluation definition."""
from math import isfinite
from random import Random


def concordance(rows):
    """Rows are (day, observed event, predicted risk). O(n log n)."""
    if any(e not in (0, 1) or not isfinite(t) or not isfinite(r)
           for t, e, r in rows):
        raise ValueError("Invalid survival observation")
    ranks = {v: i for i, v in enumerate(sorted({r for _, _, r in rows}), 1)}
    tree = [0] * (len(ranks) + 1)

    def count(i):
        total = 0
        while i:
            total += tree[i]
            i -= i & -i
        return total

    pairs = points = seen = 0
    # Later observations first. Same-day censored rows precede all events.
    pending = []
    last = None
    for day, event, risk in sorted(rows, key=lambda row: (-row[0], row[1])):
        if day != last:
            for i in pending:
                while i < len(tree):
                    tree[i] += 1
                    i += i & -i
            seen += len(pending)
            pending.clear()
            last = day
        i = ranks[risk]
        if event:
            points += count(i - 1) + count(i)
            pairs += seen
            pending.append(i)
        else:
            seen += 1
            while i < len(tree):
                tree[i] += 1
                i += i & -i
    if not pairs:
        raise ValueError("No comparable pairs")
    return points / (2 * pairs)


def score(studies):
    if set(studies) != {1, 2}:
        raise ValueError("Official score requires both studies")
    return (concordance(studies[1]) + concordance(studies[2])) / 2


if __name__ == "__main__":
    rng = Random(42)
    checked = 0
    for _ in range(1000):
        rows = [(100 + rng.randrange(6), rng.randrange(2), rng.randrange(5))
                for _ in range(rng.randrange(2, 40))]
        values = [(r > s) + 0.5 * (r == s)
                  for t, e, r in rows for u, f, s in rows
                  if e and (t < u or (t == u and not f))]
        if values:
            assert concordance(rows) == sum(values) / len(values)
            checked += 1
        else:
            try:
                concordance(rows)
            except ValueError:
                continue
            raise AssertionError("Expected undefined score")
    assert score({1: [(101, 1, 2), (101, 0, 1)],
                  2: [(101, 1, 0), (102, 1, 1), (103, 1, 2)]}) == 0.5
    print(checked, "matched, ", 1000 - checked, "undefined correctly rejected")
