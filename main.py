"""Exact set-cover benchmark solver: bitmask branch-and-bound, dominated-set
removal, forced sets, perturbed-greedy upper bounds, packing and ceiling
lower bounds, MRV branching, transposition memoisation. Elements are
relabelled rarest-first so the packing bound can greedily take the lowest
uncovered bit in O(bound) instead of scanning every uncovered element; the
cheap ceiling bound is checked before packing, packing stops at the pruning
limit, and greedy restarts stop once the upper bound meets the root lower
bound. Standard library only."""
import sys
sys.setrecursionlimit(10000)

def solve_one(U, masks):
    full = (1 << U) - 1
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1
    masks = list({m for m in masks if m})
    masks.sort(key=lambda m: -m.bit_count())
    kept = []
    for m in masks:
        for k in kept:
            if m & ~k == 0:
                break
        else:
            kept.append(m)
    masks = kept
    # Relabel elements rarest-first (bit 0 = covered by fewest kept sets).
    # The packing bound below then picks a good element by taking the lowest
    # uncovered bit, and the MRV scan meets small candidate lists early.
    if U:
        freq = [0] * U
        for m in masks:
            mm = m
            while mm:
                b = mm & -mm
                freq[b.bit_length() - 1] += 1
                mm ^= b
        newbit = [0] * U
        for pos, e in enumerate(sorted(range(U), key=lambda e: freq[e])):
            newbit[e] = 1 << pos
        remapped = []
        for m in masks:
            nm = 0
            mm = m
            while mm:
                b = mm & -mm
                nm |= newbit[b.bit_length() - 1]
                mm ^= b
            remapped.append(nm)
        masks = remapped
    M = len(masks)
    sizes = [m.bit_count() for m in masks]
    cover = [[] for _ in range(U)]
    for i, m in enumerate(masks):
        mm = m
        while mm:
            b = mm & -mm
            cover[b.bit_length() - 1].append(i)
            mm ^= b
    for lst in cover:
        lst.sort(key=lambda i: -sizes[i])
    # forced sets: element covered by exactly one set
    forced = 0
    unc0 = full
    changed = True
    used = [False] * M
    while changed:
        changed = False
        u = unc0
        while u:
            b = u & -u
            e = b.bit_length() - 1
            lst = cover[e]
            if len(lst) == 1 and not used[lst[0]]:
                used[lst[0]] = True
                forced += 1
                unc0 &= ~masks[lst[0]]
                changed = True
            u ^= b
    if not unc0:
        return forced
    # co-cover masks per element for the packing bound: co[e] is everything
    # coverable together with e, so greedily picking an uncovered element and
    # deleting its co-cover counts elements no single set can pair up; that
    # count is a lower bound on the sets still needed. Rarest-first labelling
    # makes the lowest uncovered bit a good pick. Stop at `limit`: callers
    # only need to know whether the bound reaches it.
    co = [0] * U
    for e in range(U):
        r = 0
        for i in cover[e]:
            r |= masks[i]
        co[e] = r
    def packing_lb(unc, limit=1 << 30):
        cnt = 0
        u = unc
        while u:
            b = u & -u
            cnt += 1
            if cnt >= limit:
                return cnt
            u &= ~co[b.bit_length() - 1]
        return cnt
    maxsz = max(sizes)
    lb0 = forced + max(-(-unc0.bit_count() // maxsz), packing_lb(unc0))
    # greedy upper bounds with deterministic perturbations
    best = M
    seed = 1234567
    for trial in range(16):
        unc = unc0; cnt = forced
        while unc:
            if trial == 0:
                bi = max(range(M), key=lambda i: (masks[i] & unc).bit_count())
            else:
                # score = coverage * (1 + jitter)
                bi = -1; bs = -1.0
                for i in range(M):
                    c = (masks[i] & unc).bit_count()
                    if c:
                        seed = (seed * 1103515245 + 12345) & 0x7fffffff
                        s = c * (1.0 + (seed % 1000) / 4000.0)
                        if s > bs:
                            bs = s; bi = i
            unc &= ~masks[bi]; cnt += 1
            if cnt >= best:
                break
        if cnt < best and not unc:
            best = cnt
            if best <= lb0:
                break
    if best <= lb0:
        return best
    seen = {}
    def dfs(unc, depth):
        nonlocal best
        if not unc:
            if depth < best:
                best = depth
            return
        if depth + 1 >= best:
            return
        prev = seen.get(unc)
        if prev is not None and prev <= depth:
            return
        seen[unc] = depth
        # cheap ceiling bound first; packing only if that cannot prune
        if depth + -(-unc.bit_count() // maxsz) >= best:
            return
        if depth + packing_lb(unc, best - depth) >= best:
            return
        # MRV element
        chosen_list = None
        u = unc
        while u:
            b = u & -u
            e = b.bit_length() - 1
            lst = cover[e]
            if chosen_list is None or len(lst) < len(chosen_list):
                chosen_list = lst
                if len(lst) <= 2:
                    break
            u ^= b
        # candidate effective masks, drop dominated w.r.t. unc
        cands = []
        for i in chosen_list:
            eff = masks[i] & unc
            cands.append((eff.bit_count(), eff))
        cands.sort(key=lambda x: -x[0])
        uniq = []
        for c, eff in cands:
            for _, e2 in uniq:
                if eff & ~e2 == 0:
                    break
            else:
                uniq.append((c, eff))
        for _, eff in uniq:
            dfs(unc & ~eff, depth + 1)
    dfs(unc0, forced)
    return best

def main():
    data = list(map(int, sys.stdin.buffer.read().split()))
    if not data:
        return
    idx = 0
    T = data[idx]; idx += 1
    out = []
    for _ in range(T):
        if idx >= len(data):
            break
        U = data[idx]; M = data[idx + 1]; idx += 2
        masks = []
        for _ in range(M):
            k = data[idx]; idx += 1
            m = 0
            for j in range(k):
                m |= 1 << data[idx + j]
            idx += k
            masks.append(m)
        out.append(str(solve_one(U, masks)))
    sys.stdout.write("\n".join(out) + "\n")

if __name__ == "__main__":
    main()
