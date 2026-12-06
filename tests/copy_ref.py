"""A pure-Python replica of copy_index.h (lookup drafts): the index over a sequence's own tokens, the cycle's plan, the
backoff and the MK_COPY_ORACLE source, statement for statement (the same hash, chain order and probe cap, so the same
drafts). tests/test_copy_index.py checks it against brute force and the header, built alone, against it;
tests/spec_rng_sim.py proposes its lookup drafts with it."""

M64 = (1 << 64) - 1
MAX_PROBES = 256
CHAIN_END, NO_GRAM = -1, -2


class CopyIndex:
    def __init__(self):
        self.g, self.mask, self.tok, self.prev, self.head = 0, 0, [], [], []
        self.lvl, self.orc, self.orc_ok = 0, -1, 0

    def size(self):
        return len(self.tok)

    def clear(self):
        self.tok, self.prev = [], []
        self.g, self.lvl, self.orc, self.orc_ok = 0, 0, -1, 0

    def cut(self, n):
        n = max(n, 0)
        self.orc_ok = min(self.orc_ok, n)
        for p in range(self.size() - 1, n - 1, -1):
            if self.prev[p] != NO_GRAM:
                self.head[self.bucket(p)] = self.prev[p]
        del self.tok[n:], self.prev[n:]

    def sync(self, seq, spans, gw, cap):
        """spans: [(pos, rows)] ascending, disjoint"""
        if self.g != gw or not self.head:
            nb = 1024
            while nb < max(cap, 0) and nb < (1 << 22):
                nb <<= 1
            self.head, self.mask, self.tok, self.prev, self.g = [CHAIN_END] * nb, nb - 1, [], [], gw
        n, m = len(seq), self.size()
        if m > n or (m > 0 and self.tok[m - 1] >= 0 and self.tok[m - 1] != seq[m - 1]):
            self.cut(0)
        s = 0
        for p in range(self.size(), n):
            while s < len(spans) and spans[s][0] + spans[s][1] <= p:
                s += 1
            self.push(-1 if s < len(spans) and spans[s][0] <= p else seq[p])

    def need(self, cmin, cmax):
        L = cmin
        i = 0
        while i < self.lvl and L < cmax:
            L *= 2
            i += 1
        return max(cmin, min(L, cmax))

    def backoff(self, k, a, cmin, cmiss, cmax):
        if a >= k:
            self.lvl = max(self.lvl - 1, 0)
        elif a < cmiss and self.need(cmin, cmax) < cmax:
            self.lvl += 1

    def plan(self, L, kmax):
        """(k, cont, drafts)"""
        e = self.find(L) if kmax > 0 else -1
        if e < 0:
            return 0, False, []
        d = self.take(e, kmax)
        return len(d), len(d) > 0 and self.run(e, len(d) + kmax) == len(d) + kmax, d

    def find(self, L):
        last = self.size() - 1
        if L < self.g or last < L or self.prev[last] == NO_GRAM:
            return -1
        if any(self.tok[last - i] < 0 for i in range(self.g, L)):
            return -1
        e, probes = self.prev[last], 0
        while e >= L - 1 and probes < MAX_PROBES:
            i = 0
            while i < L and self.tok[e - i] == self.tok[last - i]:
                i += 1
            if i == L:
                return e
            e, probes = self.prev[e], probes + 1
        return -1

    def take(self, e, m):
        n, d = self.size(), []
        for j in range(m):
            s = e + 1 + j
            t = self.tok[s] if s < n else d[s - n]
            if t < 0:
                break
            d.append(t)
        return d

    def run(self, e, m):
        n = self.size()
        for j in range(m):
            s = e + 1 + j
            if s >= n:
                return m
            if self.tok[s] < 0:
                return j
        return m

    def push(self, t):
        p = self.size()
        self.tok.append(t)
        pv = NO_GRAM
        if self.gram(p):
            b = self.bucket(p)
            pv, self.head[b] = self.head[b], p
        self.prev.append(pv)

    def gram(self, p):
        if self.g <= 0 or p < self.g - 1:
            return False
        return all(self.tok[i] >= 0 for i in range(p - self.g + 1, p + 1))

    def bucket(self, p):
        h = 0xcbf29ce484222325
        for i in range(p - self.g + 1, p + 1):
            h = ((h ^ (self.tok[i] & 0xFFFFFFFF)) * 0x100000001b3) & M64
        h ^= h >> 29
        h = (h * 0xbf58476d1ce4e5b9) & M64
        h ^= h >> 32
        return h & self.mask

    def oracle(self, seqs, seq, kmax):
        """(k, cont, drafts)"""
        n = len(seq)

        def agrees(s, frm):
            o = seqs[s]
            return len(o) > n and o[frm:n] == seq[frm:n]

        if self.orc < 0 or not agrees(self.orc, self.orc_ok if self.orc_ok <= n else 0):
            self.orc = next((s for s in range(len(seqs)) if agrees(s, 0)), -1)
        self.orc_ok = 0 if self.orc < 0 else n
        if self.orc < 0 or kmax <= 0:
            return 0, False, []
        o = seqs[self.orc]
        left = len(o) - n
        k = min(left, kmax)
        return k, left >= k + kmax, o[n:n + k]


def oracle_load(text, vocab):
    """copy_oracle_load's parse of a file's bytes: [[ids]] (ValueError: what it refuses)"""
    v, num = [[]], ""
    for ch in [*text, None]:  # (None: the end of the file)
        if ch is not None and "0" <= ch <= "9":
            num += ch
            continue
        if num:
            x = int(num) if len(num) <= 9 else -1
            if x < 0 or x >= vocab:
                raise ValueError(f"token id {num} out of range")
            v[-1].append(x)
            num = ""
        if ch is None:
            break
        if ch == "\n":
            if v[-1]:
                v.append([])
        elif ch not in " ,\t\r":
            raise ValueError(f"byte {ord(ch)}")
    if not v[-1]:
        v.pop()
    if not v:
        raise ValueError("no token sequence")
    return v


def brute_find(tok, L):
    """the newest e <= len(tok) - 2 with tok[e - L + 1 .. e] == the last L tokens, none of them -1 (-1: none)"""
    n = len(tok)
    if n < L + 1 or any(t < 0 for t in tok[n - L:]):
        return -1
    suf = tok[n - L:]
    for e in range(n - 2, L - 2, -1):
        if tok[e - L + 1:e + 1] == suf:
            return e
    return -1
