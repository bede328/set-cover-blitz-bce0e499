"""Exact minimum set cover, least CPU.

Method: dedupe and drop dominated subsets; packed-gain representation
(all subset gains in 8-bit lanes of one big integer, updated
incrementally); rarity-weighted greedy upper bound; then a decision
search from ub-1 downward branching on the rarest uncovered element,
pruned by a SWAR histogram bound on the packed gains (sum of the r
largest gains must reach the uncovered count, checked lane-parallel)
plus a failed/succeeded memo keyed by the uncovered mask.
Reads the single /input/<id>.in file, writes /output/<id>.out.
"""
import os


def solve_instance(U, masks):
    full = (1 << U) - 1
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1
    masks = [m for m in set(masks) if m]
    masks.sort(key=int.bit_count, reverse=True)
    if True:
        keep = []
        for m in masks:
            for k in keep:
                if m & ~k == 0:
                    break
            else:
                keep.append(m)
        masks = keep
    M = len(masks)
    sizes = [m.bit_count() for m in masks]
    maxsize = sizes[0]

    elem_subs = [[] for _ in range(U)]
    for j, m in enumerate(masks):
        mm = m
        while mm:
            b = mm & -mm
            elem_subs[b.bit_length() - 1].append(j)
            mm ^= b
    deg = [len(s) for s in elem_subs]
    packed_col = [0] * U
    for e in range(U):
        p = 0
        for j in elem_subs[e]:
            p += 1 << (8 * j)
        packed_col[e] = p
    root_packed = 0
    for p in packed_col:
        root_packed += p
    order_deg = sorted(range(U), key=lambda e: deg[e])
    order_pairs = [(1 << e, e) for e in order_deg]
    inv_deg = [1.0 / d for d in deg]
    rarity = []
    for m in masks:
        s = 0.0
        mm = m
        while mm:
            b = mm & -mm
            s += inv_deg[b.bit_length() - 1]
            mm ^= b
        rarity.append(s)
    for e in range(U):
        elem_subs[e].sort(key=lambda j: rarity[j], reverse=True)
    R = (1 << (8 * M)) // 255  # lanes of 1
    H = 128 * R
    Ccache = [(128-t)*R for t in range(42)]

    def greedy(alpha):
        uncovered = full
        packed = root_packed
        chosen = []
        while uncovered:
            gains = packed.to_bytes(M, "little")
            if alpha == 0.0:
                j = gains.index(max(gains))
            else:
                best = -1.0
                j = 0
                for jj in range(M):
                    gj = gains[jj]
                    if gj:
                        v = gj + alpha * rarity[jj]
                        if v > best:
                            best = v
                            j = jj
            chosen.append(j)
            g = masks[j] & uncovered
            while g:
                b = g & -g
                packed -= packed_col[b.bit_length() - 1]
                g ^= b
            uncovered &= ~masks[j]
        i = 0
        while i < len(chosen):
            rest = 0
            for t, jj in enumerate(chosen):
                if t != i:
                    rest |= masks[jj]
            if rest == full:
                chosen.pop(i)
            else:
                i += 1
        return len(chosen)

    ub = greedy(1.0)

    # lower bounds: ceil, top-sizes, dual inv-maxgain scaled
    lb = -(-U // maxsize)
    s = 0
    for i, g in enumerate(sizes):
        s += g
        if s >= U:
            if i + 1 > lb:
                lb = i + 1
            break
    if lb >= ub:
        return ub

    memo = {}
    packed_cache = {}

    def dfs(uncovered, r, packed,
            masks=masks, elem_subs=elem_subs, packed_col=packed_col,
            order_pairs=order_pairs, rarity=rarity,
            memo=memo, cache=packed_cache, H=H, R=R, Ccache=Ccache,
            M=M, maxsize=maxsize):
        if not uncovered:
            return True
        if r == 0:
            return False
        mv = memo.get(uncovered, 0)
        if mv > r:
            return False
        if mv < 0 and -mv <= r + 1:
            return True
        cnt = uncovered.bit_count()
        if cnt > r * maxsize:
            if mv <= r:
                memo[uncovered] = r + 1
            return False
        need = (cnt + r - 1) // r
        if need > 1:
            c = Ccache[need]
            x = (packed + c) & H
            if not x:
                if mv <= r:
                    memo[uncovered] = r + 1
                return False
            # histogram bound: sum_s min(r, count_s) must reach cnt;
            # s>=need part must reach d, s<need part at most r each
            d = cnt - r * (need - 1)
            # downward: count_s for s<need may be < r
            t = need - 1
            while t >= 1:
                c = Ccache[t]
                a = ((packed + c) & H).bit_count()
                if a >= r:
                    break
                d += r - a
                t -= 1
            a = x.bit_count()
            acc = a if a < r else r
            t = need
            while acc < d:
                t += 1
                c = Ccache[t]
                a = ((packed + c) & H).bit_count()
                if not a:
                    if mv <= r:
                        memo[uncovered] = r + 1
                    return False
                acc += a if a < r else r
        for bit, e in order_pairs:
            if uncovered & bit:
                break
        cands = elem_subs[e]
        for j in cands:
            m = masks[j]
            g = m & uncovered
            sub = cache.get(g)
            if sub is None:
                sub = 0
                gg = g
                while gg:
                    b = gg & -gg
                    sub += packed_col[b.bit_length() - 1]
                    gg ^= b
                cache[g] = sub
            if dfs(uncovered & ~m, r - 1, packed - sub):
                if mv >= 0 or -mv > r + 1:
                    memo[uncovered] = -(r + 1)
                return True
        if mv <= r:
            memo[uncovered] = r + 1
        return False

    k = ub - 1
    while k >= lb:
        if dfs(full, k, root_packed):
            ub = k
            k -= 1
        else:
            break
    return ub


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    T = nums[0]
    i = 1
    out = []
    for _ in range(T):
        U = nums[i]
        M = nums[i + 1]
        i += 2
        masks = []
        for _ in range(M):
            k = nums[i]
            i += 1
            m = 0
            for _ in range(k):
                m |= 1 << nums[i]
                i += 1
            masks.append(m)
        out.append(str(solve_instance(U, masks)))
    return "\n".join(out) + "\n"


def main():
    names = os.listdir("/input")
    name = names[0]
    with open("/input/" + name, "rb") as f:
        data = f.read()
    result = solve(data)
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open("/output/" + out_name, "w") as f:
        f.write(result)


if __name__ == "__main__":
    main()
