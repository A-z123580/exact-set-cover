"""Exact minimum set cover for a batch of instances (U<=40, M<=64).

Gate contract: read the single /input/<id>.in file, write the
answers to /output/<id>.out (stdout is not read). With no /input
file it falls back to stdin -> stdout for local use. Input is T,
then per instance "U M" and M subset lines; output is one line per
instance: the fewest subsets covering the universe, or -1.

Method: bitmask branch-and-bound. Dominated subsets are dropped,
elements are relabelled rarest-first, forced subsets are taken,
perturbed greedy runs give an upper bound, and DFS with MRV
branching is pruned by a ceiling bound, a packing lower bound
(elements no single subset can pair up) and a transposition memo.
"""
import os
import sys

sys.setrecursionlimit(10000)


def solve_one(universe, masks):
    full = (1 << universe) - 1
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1
    # Drop empty/duplicate subsets and any subset contained in another.
    masks = sorted({m for m in masks if m}, key=int.bit_count, reverse=True)
    kept = []
    for m in masks:
        if not any(m & ~k == 0 for k in kept):
            kept.append(m)
    masks = kept
    if not masks:
        return 0
    # Relabel rarest-first: bit 0 is covered by the fewest subsets, so
    # the packing bound's lowest-bit pick is a good one.
    freq = [0] * universe
    for m in masks:
        while m:
            bit = m & -m
            freq[bit.bit_length() - 1] += 1
            m ^= bit
    new_bit = [0] * universe
    for pos, elem in enumerate(sorted(range(universe), key=freq.__getitem__)):
        new_bit[elem] = 1 << pos
    relabelled = []
    for m in masks:
        nm = 0
        while m:
            bit = m & -m
            nm |= new_bit[bit.bit_length() - 1]
            m ^= bit
        relabelled.append(nm)
    masks = relabelled
    count = len(masks)
    sizes = [m.bit_count() for m in masks]
    cover = [[] for _ in range(universe)]
    for i, m in enumerate(masks):
        while m:
            bit = m & -m
            cover[bit.bit_length() - 1].append(i)
            m ^= bit
    for lst in cover:
        lst.sort(key=lambda i: -sizes[i])
    # Take forced subsets (sole cover of some element) to a fixpoint.
    forced = 0
    uncovered = full
    used = [False] * count
    changed = True
    while changed:
        changed = False
        rest = uncovered
        while rest:
            bit = rest & -rest
            lst = cover[bit.bit_length() - 1]
            if len(lst) == 1 and not used[lst[0]]:
                used[lst[0]] = True
                forced += 1
                uncovered &= ~masks[lst[0]]
                changed = True
            rest ^= bit
    if not uncovered:
        return forced
    # co[e]: everything coverable together with e. Greedily taking an
    # uncovered element and deleting its co-cover counts elements no
    # one subset pairs up -- a lower bound on subsets still needed.
    co = [0] * universe
    for elem in range(universe):
        merged = 0
        for i in cover[elem]:
            merged |= masks[i]
        co[elem] = merged

    def packing_lb(unc, limit=1 << 30):
        bound = 0
        while unc:
            bit = unc & -unc
            bound += 1
            if bound >= limit:
                return bound
            unc &= ~co[bit.bit_length() - 1]
        return bound

    max_size = max(sizes)
    root_lb = forced + max(-(-uncovered.bit_count() // max_size),
                           packing_lb(uncovered))
    # Perturbed greedy upper bounds (deterministic LCG jitter).
    best = count
    seed = 987654321
    for trial in range(16):
        unc, taken = uncovered, forced
        while unc:
            pick, pick_score = -1, -1.0
            for i in range(count):
                gain = (masks[i] & unc).bit_count()
                if not gain:
                    continue
                if trial:
                    seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF
                    score = gain * (1.0 + (seed % 1000) / 4000.0)
                else:
                    score = float(gain)
                if score > pick_score:
                    pick, pick_score = i, score
            unc &= ~masks[pick]
            taken += 1
            if taken >= best:
                break
        if not unc and taken < best:
            best = taken
            if best <= root_lb:
                return best
    seen = {}

    def dfs(unc, depth):
        nonlocal best
        if not unc:
            best = min(best, depth)
            return
        if depth + 1 >= best:
            return
        if seen.get(unc, 1 << 30) <= depth:
            return
        seen[unc] = depth
        if depth + -(-unc.bit_count() // max_size) >= best:
            return
        if depth + packing_lb(unc, best - depth) >= best:
            return
        # Branch on the uncovered element with fewest covering subsets.
        branch = None
        rest = unc
        while rest:
            bit = rest & -rest
            lst = cover[bit.bit_length() - 1]
            if branch is None or len(lst) < len(branch):
                branch = lst
                if len(lst) <= 2:
                    break
            rest ^= bit
        candidates = sorted((masks[i] & unc for i in branch),
                            key=int.bit_count, reverse=True)
        effective = []
        for eff in candidates:
            if not any(eff & ~other == 0 for other in effective):
                effective.append(eff)
        for eff in effective:
            dfs(unc & ~eff, depth + 1)

    dfs(uncovered, forced)
    return best


def run(data):
    numbers = list(map(int, data.split()))
    if not numbers:
        return b""
    pos = 1
    answers = []
    for _ in range(numbers[0]):
        if pos >= len(numbers):
            break
        universe, subsets = numbers[pos], numbers[pos + 1]
        pos += 2
        masks = []
        for _ in range(subsets):
            k = numbers[pos]
            pos += 1
            mask = 0
            for elem in numbers[pos:pos + k]:
                mask |= 1 << elem
            pos += k
            masks.append(mask)
        answers.append(str(solve_one(universe, masks)))
    return ("\n".join(answers) + "\n").encode()


def main():
    gate = None
    try:
        names = sorted(n for n in os.listdir("/input") if n.endswith(".in"))
        if names:
            gate = names[0]
    except OSError:
        pass
    if gate:
        with open("/input/" + gate, "rb") as fh:
            result = run(fh.read())
        os.makedirs("/output", exist_ok=True)
        with open("/output/" + gate[:-3] + ".out", "wb") as fh:
            fh.write(result)
    else:
        sys.stdout.buffer.write(run(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
