"""Standalone exact rational and Gaussian-rational verification suite for Paper A.

Uses only the Python 3.9+ standard library (zero floating-point operations).
Refuses execution with assertions disabled (-O).
Run with: python3 -B verify_paperA.py
"""
if not __debug__:
    raise SystemExit("Assertions must be enabled (do not run with python -O).")

from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product
from math import comb, gcd, prod

P_MOD = 1000003


# ============================================================================
# Exact Q(i) and rational linear algebra helpers
# ============================================================================

class Z:
    """Exact Gaussian rational a + bi in Q(i)."""

    __slots__ = ("a", "b")

    def __init__(self, a=0, b=0):
        self.a, self.b = F(a), F(b)

    def __add__(self, y):
        if isinstance(y, Z):
            return Z(self.a + y.a, self.b + y.b)
        return Z(self.a + y, self.b)

    __radd__ = __add__

    def __neg__(self):
        return Z(-self.a, -self.b)

    def __sub__(self, y):
        return self + (-y)

    def __rsub__(self, y):
        return y + (-self)

    def __mul__(self, y):
        if isinstance(y, Z):
            return Z(self.a * y.a - self.b * y.b, self.a * y.b + self.b * y.a)
        return Z(self.a * y, self.b * y)

    __rmul__ = __mul__

    def conjugate(self):
        return Z(self.a, -self.b)

    def __truediv__(self, y):
        z = self * y.conjugate()
        d = sq(y)
        return Z(z.a / d, z.b / d)

    def __bool__(self):
        return bool(self.a or self.b)

    def __eq__(self, y):
        return not (self - y)


I_UNIT = Z(0, 1)
PHASE = (1, I_UNIT, -1, -I_UNIT)
HALF = Z(F(1, 2), F(1, 2))  # squared modulus 1/2
U_MAT = [[F(3, 5), I_UNIT * F(4, 5)], [I_UNIT * F(4, 5), F(3, 5)]]
H_MAT = [[HALF, HALF], [HALF, -HALF]]
BITS = range(2)


def sq(x):
    return x.a * x.a + x.b * x.b if isinstance(x, Z) else F(x * x)


def norm2(v):
    return sum(sq(x) for x in v)


def flat(A):
    return [x for row in A for x in row]


def tr(A):
    return list(map(list, zip(*A)))


def adj(A):
    return [[x.conjugate() for x in row] for row in tr(A)]


def scale(c, A):
    return [[c * x for x in row] for row in A]


def mat_add(A, B, c=1):
    return [[x + c * y for x, y in zip(a, b)] for a, b in zip(A, B)]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def mul(A, B):
    cols = tr(B)
    return [[dot(a, b) for b in cols] for a in A]


def kron(A, B):
    return [[x * y for x in a for y in b] for a in A for b in B]


def diag(v):
    return [[x if j == i else 0 for j in range(len(v))] for i, x in enumerate(v)]


def eye(d):
    return diag([1] * d)


def rank_exact(A):
    rows = [[Z() + x for x in row] for row in A]
    r = 0
    for j in range(len(A[0])):
        p = next((i for i in range(r, len(A)) if rows[i][j]), None)
        if p is None:
            continue
        rows[p], rows[r] = rows[r], rows[p]
        for i in range(r + 1, len(rows)):
            if rows[i][j]:
                c = rows[i][j] / rows[r][j]
                rows[i] = [x - c * y for x, y in zip(rows[i], rows[r])]
        r += 1
    return r


def op_bound(A, cap):
    """Exact Hermitian Schur-complement certificate for A* A <= cap I."""
    n = len(A[0])
    G = mat_add(scale(F(cap), eye(n)), mul(adj(A), A), -1)
    assert adj(G) == G
    for k in range(n):
        d = Z() + G[k][k]
        assert not d.b and d.a >= 0
        if not d:
            assert not any(G[k][k:])
            continue
        for i in range(k + 1, n):
            if G[i][k]:
                c = G[i][k] / d
                for j in range(k + 1, n):
                    G[i][j] -= c * G[k][j]


def psd_real(A):
    A = [list(map(F, row)) for row in A]
    while A:
        a = A[0][0]
        if a < 0 or (not a and any(A[0])):
            return False
        if a:
            A = [[x - F(y * z, a) for x, y in zip(row[1:], A[0][1:])]
                 for row in A[1:] for z in [row[0]]]
        else:
            A = [row[1:] for row in A[1:]]
    return True


def reduce_rows_mod(rows, n, prime=P_MOD):
    A = [[x % prime for x in row] for row in rows]
    pivots = []
    for j in range(n):
        k = len(pivots)
        i = next((i for i in range(k, len(A)) if A[i][j]), None)
        if i is None:
            continue
        A[k], A[i] = A[i], A[k]
        a = pow(A[k][j], -1, prime)
        A[k] = [a * x % prime for x in A[k]]
        for i, row in enumerate(A):
            if i != k and row[j]:
                A[i] = [(x - row[j] * y) % prime for x, y in zip(row, A[k])]
        pivots.append(j)
    return A[:len(pivots)], pivots


def nullspace_mod(rows, n):
    R, pivots = reduce_rows_mod(rows, n)
    for j in range(n):
        if j not in pivots:
            v = [0] * n
            v[j] = 1
            for i, p in enumerate(pivots):
                v[p] = -R[i][j] % P_MOD
            yield v


def sign_bin(t, u):
    return (-1) ** (bin(t & u).count("1"))


def partitions(v):
    if not v:
        yield ()
        return
    for p in partitions(v[1:]):
        yield (v[0],) + p
        for j, block in enumerate(p):
            yield p[:j] + (v[0] + block,) + p[j + 1:]


def part_cost(p, edges):
    return sum(w * (sum(bool(set(e).intersection(b)) for b in p) - 1)
               for e, w in edges.items())


def part_minima(v, t, edges):
    m = {}
    for p in partitions(v):
        if all(set(b).intersection(t) for b in p):
            c = part_cost(p, edges)
            m[len(p)] = min(c, m.get(len(p), c))
    return m


def part_deficit(m, r):
    return max((t - 1) * r - c for t, c in m.items())


def unit_edges(words):
    return dict.fromkeys(words.split(), 1)


def flatten_dict(array, left):
    def key(w):
        return tuple(w[i] for i in left), tuple(x for i, x in enumerate(w) if i not in left)
    entries = {key(w): v for w, v in array.items() if v}
    rows = sorted({r for r, c in entries})
    cols = sorted({c for r, c in entries})
    return [[entries.get((r, c), 0) for c in cols] for r in rows]


# ============================================================================
# 1. Appendix A: Real sparse PSD rank theorem, rational relations & Step B
# ============================================================================

def orthogonalize_int(x, basis):
    for y in basis:
        a, b = dot(y, y), dot(x, y)
        x = [a * u - b * v for u, v in zip(x, y)]
        g = gcd(*x)
        assert g
        x = [u // g for u in x]
    return x


def gram_columns(edges, d):
    C = []
    for j, edge in enumerate(edges):
        basis = []
        for i, old in enumerate(C):
            if edge.isdisjoint(edges[i]):
                basis.append(orthogonalize_int(old, basis))
        seed = [pow(13 + j, 5 + i, 10007) - 5003 for i in range(d)]
        C.append(orthogonalize_int(seed, basis))
    return C


def check_sparse_psd_ranks():
    assert all(P_MOD % i for i in range(2, 1001))
    k4 = list(combinations("0123", 2))
    k5 = list(combinations("01234", 2))
    k23 = list(product("01", "234"))
    fano = "012 034 056 135 146 236 245".split()
    h8_edges = "Ar Ar Cr Cr As As BDs BDs Cp Cp BDq BDq pq pq ps qr rs".split()

    cases = [
        ("scout", "1234", "12 13 24 134".split(), 2, "1 2 3 4"),
        ("K4", "0123", k4, 2, "0123"),
        ("K4 at cut", "0123", k4, 3, "0 1 2 3"),
        ("K5", "01234", k5, 3, "0 1 2 3 4"),
        ("doubled C4", "0123", "01 12 23 30".split() * 2, 3, "0 1 2 3"),
        ("K2,3", "01234", k23, 2, "0 1 2 3 4"),
        ("Fano", "0123456", fano, 2, "0123456"),
        ("Fano at cut", "0123456", fano, 3, "0 1 2 3 4 5 6"),
        ("cyclic 3-unif", "012345", [("012345" * 2)[i:i + 3] for i in range(6)], 2, "012345"),
        ("cyclic 4-unif", "01234567", [("01234567" * 2)[i:i + 4] for i in range(8)], 3, "01234567"),
        ("tight cut", "0123456", k4 + "45 56 64 04 15".split(), 2, "0123 4 5 6"),
        ("K5 tight cut", "01234567", k5 + "56 67 75 05 16".split(), 2, "01234 5 6 7"),
        ("full parallel", "0123", ["0123"] * 2, 2, "0123"),
        ("path at cut", "0123", "01 12 23".split(), 1, "0123"),
        ("disconnected", "0123", ["01", "23"], 0, "0123"),
        ("routed 12 via 5", "12345", "15 52 13 24 134".split(), 2, "1 2 3 4 5"),
        ("H8 r=3", "ABCDrspq", h8_edges, 3, "A BD C r s p q"),
        ("H8 r=4", "ABCDrspq", h8_edges, 4, "A B D C r s p q"),
    ]
    nontrivial_rel_cases = {}
    for name, vertices, edge_list, r, witness in cases:
        edges = [set(e) for e in edge_list]
        m, d = len(edges), len(edges) - r
        stars = {v: {j for j, e in enumerate(edges) if v in e} for v in vertices}
        assert all(len(S) >= r for S in stars.values())
        C = gram_columns(edges, d)
        Sigma = [[dot(x, y) for y in C] for x in C]
        for i, j in combinations(range(m), 2):
            if edges[i].isdisjoint(edges[j]):
                assert Sigma[i][j] == 0
        for cols in combinations(C, d):
            assert len(reduce_rows_mod(cols, d)[1]) == d
        checks, owners = [], []
        for S in stars.values():
            outside = [C[j] for j in range(m) if j not in S]
            local = [[dot(col, u) % P_MOD for col in C] for u in nullspace_mod(outside, d)]
            assert len(local) == len(S) - r
            assert all(a[j] == 0 for a in local for j in range(m) if j not in S)
            checks.extend(local)
            owners.extend([S] * len(local))
        h = len(reduce_rows_mod(checks, m)[1])
        # Modular check of bilinear relation identity (A.6)
        kernel = list(nullspace_mod(tr(C), m))
        relations = list(nullspace_mod(tr(checks), len(checks)))
        annihilators = list(nullspace_mod(checks, m))
        assert len(kernel) == r
        if relations and annihilators:
            nontrivial_rel_cases[name] = (len(relations), len(annihilators))
        for w in annihilators:
            Zm = []
            for S in owners:
                system = [[v[j] for v in kernel] + [w[j]] for j in S]
                R, pivots = reduce_rows_mod(system, r)
                z = [row[-1] for row in R]
                assert len(pivots) == r
                assert all(dot(z, row[:-1]) % P_MOD == row[-1] for row in system)
                Zm.append(z)
            for rel in relations:
                for col in tr(Zm):
                    coeff = [a * b % P_MOD for a, b in zip(rel, col)]
                    assert all(dot(coeff, row) % P_MOD == 0 for row in tr(checks))
        parts = witness.split()
        assert sorted("".join(parts)) == sorted(vertices)
        upper = sum(len(set.union(*(stars[v] for v in J))) - r for J in parts)
        assert h == upper, (name, h, upper)
    assert nontrivial_rel_cases == {
        "Fano": (2, 2),
        "cyclic 3-unif": (2, 2),
        "cyclic 4-unif": (3, 3),
        "K5 tight cut": (2, 3),
        "H8 r=3": (1, 4),
    }

    # Exact check of bilinear relation identity (A.6) over Q on full bases
    b_vec = [2, 3, 5, 7, 11, 13]
    owners_q = [(3 * g + i, 3 * g + (i + 1) % 3) for g in BITS for i in range(3)]
    checks_q = [[F(int(k == i) - int(k == j), b_vec[k]) for k in range(6)]
                for i, j in owners_q]
    assert rank_exact(checks_q) == 4 and all(dot(row, b_vec) == 0 for row in checks_q)
    for g, h_idx in product(BITS, repeat=2):
        rel = [int(i // 3 == g) for i in range(6)]
        w = [v * int(i // 3 == h_idx) for i, v in enumerate(b_vec)]
        z = [F(w[i], b_vec[i]) for i, j in owners_q]
        assert all(w[j] == z[k] * b_vec[j] for k, (i, j) in enumerate(owners_q))
        assert not any(mul([rel], checks_q)[0]) and not any(dot(row, w) for row in checks_q)
        assert not any(mul([[a * d for a, d in zip(rel, z)]], checks_q)[0])

    # Exact Step B Schur-complement tangent curve over Q
    X = [[1, 1], [1, -1]]
    U0 = [[2, 0], [-1, 3]]
    V0 = [[1, 0], [0, -2]]
    I2 = [[1, 0], [0, 1]]

    def blocks(H0, Y0, Z0):
        return [a + b for a, b in zip(H0, Y0)] + [list(a) + b for a, b in zip(tr(Y0), Z0)]

    def curve(t):
        Y0 = mat_add(X, U0, t)
        Z0 = mat_add(I2, V0, t)
        inv = [[1 / Z0[0][0], 0], [0, 1 / Z0[1][1]]]
        return blocks(mul(mul(Y0, inv), tr(Y0)), Y0, Z0)

    S0 = curve(F(0))
    B0 = I2 + [[-x for x in row] for row in tr(X)]
    assert mul(S0, B0) == [[0, 0]] * 4
    D0 = blocks([[0, 0], [0, 0]], U0, V0)
    H0 = mul(mul(tr(B0), D0), B0)
    D_tan = blocks([[-x for x in row] for row in H0], U0, V0)
    assert mul(mul(tr(B0), D_tan), B0) == [[0, 0]] * 2
    grid = [F(-1, 5), F(0), F(1, 7), F(1, 4)]
    values = []
    for t in grid:
        A_t = curve(t)
        assert A_t[2][3] == A_t[3][2] == 0 and A_t[2][2] > 0 and A_t[3][3] > 0
        W_t = [[A_t[i][j] / A_t[j][j] for j in (2, 3)] for i in range(4)]
        Z_t = [row[2:] for row in A_t[2:]]
        assert W_t[2:] == I2 and mul(mul(W_t, Z_t), tr(W_t)) == A_t
        values.append([[x * (1 + t) * (1 - 2 * t) for x in row] for row in A_t])
    coeff, coeff2 = [], []
    for t in grid:
        val, der, der2 = F(1), F(0), F(0)
        for u in grid:
            if u != t:
                val, der, der2 = (
                    -u * val / (t - u),
                    (val - u * der) / (t - u),
                    (2 * der - u * der2) / (t - u),
                )
        coeff.append(der)
        coeff2.append(der2)
    derivative = [[F(0)] * 4 for _ in range(4)]
    second_deriv = [[F(0)] * 4 for _ in range(4)]
    for a, a2, A_t in zip(coeff, coeff2, values):
        derivative = mat_add(derivative, A_t, a)
        second_deriv = mat_add(second_deriv, A_t, a2)
    assert mat_add(derivative, S0) == D_tan
    # Exact curvature H''(0) = 2(U - XV)(U - XV)^T = 10 I_2
    # Since f(t) = (1 - t - 2t^2) Sigma(t), f''(0) = Sigma''(0) - 2 Sigma'(0) - 4 Sigma(0).
    H_curv = mat_add(mat_add(second_deriv, D_tan, 2), S0, 4)
    H_curv_tl = [row[:2] for row in H_curv[:2]]
    UXV = mat_add(U0, mul(X, V0), -1)
    assert H_curv_tl == scale(2, mul(UXV, tr(UXV))) == scale(10, I2)
    assert curve(grid[2]) != mat_add(S0, D_tan, grid[2])
    print("App. A   18 full-star rank instances (15 topologies), Q-field relations, Step B curve & curvature")


# ============================================================================
# 2. Sections 2-3: Mixed SEP converse, integer/DP/box & recursive carry protocols
# ============================================================================

def check_sep_and_protocols():
    # Non-real Q(i) mixed rank-2 trace-decreasing SEP instrument on Bell triangle
    V = kron(U_MAT, H_MAT)
    A = mul(diag([F(3, 5), F(4, 5), 0, F(5, 13)]), V)
    D = mul(diag([F(4, 5), F(3, 5), 1, F(12, 13)]), V)
    assert mat_add(mul(adj(A), A), mul(adj(D), D)) == eye(4)
    B, C = kron(H_MAT, U_MAT), kron(U_MAT, U_MAT)
    assert mul(adj(B), B) == mul(adj(C), C) == eye(4)
    labels = range(4)
    words = list(product(BITS, repeat=3))
    out = []
    for J in (A, scale(I_UNIT * F(3, 5), D[::-1])):
        T = [sum(J[i][2 * x + y] * B[j][2 * x + z] * C[k][2 * y + z] for x, y, z in words)
             for i, j, k in product(labels, repeat=3)]
        assert any(isinstance(x, Z) and x.b for x in T)
        for i in labels:
            assert sq(T[21 * i]) <= norm2(J[i]) * norm2(B[i]) * norm2(C[i])
        out.append(T)
    assert rank_exact(out) == 2
    p_sep = sum(norm2(t) for t in out) / 8
    hit_sep = sum(sq(sum(t[21 * i] for i in labels)) for t in out) / 32
    f_sep = hit_sep / p_sep
    assert 0 < hit_sep < p_sep < 1
    assert p_sep * (4 * f_sep) ** 2 <= 8 and p_sep * 4 * f_sep <= 4 and 4 * f_sep <= 4

    # Full Q=3, b=2 DP score protocol + helper swap + Q=8, b=1 box protocol
    STARS = ((0, 1, 3), (0, 2), (1, 3), (2, 3))

    def star(x, i):
        return tuple(tuple(col[k] for k in STARS[i]) for col in x)

    def global_checks(col):
        u, v, s, t = col
        return u + v + t, u + s - t

    def score_fn(i, local, lift):
        a, d = lift
        if i == 0:
            u, v, t = local
            return (u + v + t - a) ** 2 + (u - t - d) ** 2
        if i == 1:
            u, s = local
            return s * s + 2 * s * (u - d)
        if i == 2:
            return 0
        s, t = local
        return -2 * s * t

    def score_vec(x, lifts):
        return tuple(sum(score_fn(i, loc, g) for loc, g in zip(star(x, i), lifts))
                     for i in range(4))

    def plus(a, b, sign=1):
        return tuple(x + sign * y for x, y in zip(a, b))

    def common_index(options, lifts):
        b = len(lifts)
        rows = [[(x, score_vec((x,), (g,))) for x in ws] for g, ws in zip(lifts, options)]
        H = [Counter() for _ in range(b + 1)]
        H[b][(0, 0, 0, 0)] = 1
        for j in reversed(range(b)):
            for x, v in rows[j]:
                for u, count in H[j + 1].items():
                    H[j][plus(u, v)] += count
        goal = max(H[0], key=H[0].get)

        def rank_w(word):
            u, ans = goal, 0
            for j, col in enumerate(word):
                for x, v in rows[j]:
                    rem = plus(u, v, -1)
                    if col == x:
                        u = rem
                        break
                    ans += H[j + 1][rem]
            assert u == (0, 0, 0, 0)
            return ans

        def unrank_w(index):
            u, res = goal, []
            for j in range(b):
                for x, v in rows[j]:
                    rem = plus(u, v, -1)
                    count = H[j + 1][rem]
                    if index < count:
                        res.append(x)
                        u = rem
                        break
                    index -= count
            assert index == 0 and u == (0, 0, 0, 0)
            return tuple(res)

        return goal, H[0][goal], rank_w, unrank_w

    Q, b = 3, 2
    cols = list(product(range(Q), repeat=4))
    options, lifts = [], []
    for a in range(Q):
        count = Counter(global_checks(x) for x in cols
                        if tuple(y % Q for y in global_checks(x)) == (a, 0))
        assert sum(count.values()) == Q ** 2
        g = max(count, key=count.get)
        lifts.append(g)
        options.append([x for x in cols if global_checks(x) == g])
    plans, owner_support = {}, set()
    for syndrome in product(range(Q), repeat=b):
        gs = tuple(lifts[s] for s in syndrome)
        goal, length, rank_w, unrank_w = common_index([options[s] for s in syndrome], gs)
        assert sum(goal) == 0
        masks = []
        for i, S in enumerate(STARS):
            mask = set()
            for local in product(product(range(Q), repeat=len(S)), repeat=b):
                if i == 0 and tuple(sum(z) % Q for z in local) != syndrome:
                    continue
                if sum(score_fn(i, z, g) for z, g in zip(local, gs)) == goal[i]:
                    mask.add(local)
            masks.append(mask)
        assert owner_support.isdisjoint(masks[0])
        owner_support.update(masks[0])
        plans[syndrome] = (gs, masks, length, rank_w, unrank_w, [])

    for x in product(cols, repeat=b):
        syndrome = tuple(global_checks(col)[0] % Q for col in x)
        gs, masks, _, _, _, survivors = plans[syndrome]
        if all(star(x, i) in mask for i, mask in enumerate(masks)):
            assert tuple(map(global_checks, x)) == gs
            survivors.append(x)

    sizes = [plan[2] for plan in plans.values()]
    L_out = 1 << (min(sizes).bit_length() - 1)
    assert L_out >= 2
    records, prob_dp = [], F(0)
    for gs, masks, length, rank_w, unrank_w, survivors in plans.values():
        assert len(survivors) == length
        assert all(unrank_w(rank_w(x)) == x for x in survivors)
        assert all(rank_w(unrank_w(j)) == j for j in range(length))
        local = [{star(x, i): rank_w(x) for x in survivors} for i in range(4)]
        assert all(sorted(K.values()) == list(range(length)) for K in local)
        coverage = Counter()
        for start in range(length):
            relabel = {(start + j) % length: j for j in range(L_out)}
            coverage.update(relabel.keys())
            Kraus = [{s: relabel[j] for s, j in K.items() if j in relabel} for K in local]
            out_w = Counter()
            for x in survivors:
                if all(star(x, i) in K for i, K in enumerate(Kraus)):
                    out_w[tuple(K[star(x, i)] for i, K in enumerate(Kraus))] += 1
            assert out_w == Counter({(j,) * 4: 1 for j in range(L_out)})
            prob_dp += F(sum(a * a for a in out_w.values()), L_out * Q ** (4 * b))
            records.append((Kraus, [unrank_w(j) for j in relabel]))
        assert coverage == Counter({j: L_out for j in range(length)})
    assert prob_dp == F(sum(sizes), Q ** (4 * b))

    # Helper swap composition (T=1234, helper=5)
    N_swap = Q ** b
    W_swap = 1 << (N_swap - 1).bit_length()
    frame, prob_h = Counter(), F(0)
    for delta in range(N_swap):
        for t in range(W_swap):
            bra = {(u, (u + delta) % N_swap): sign_bin(t, u) for u in range(N_swap)}
            for a_k, x_v in bra.items():
                for b_k, y_v in bra.items():
                    frame[a_k, b_k] += x_v * y_v
            corrected = {(u, (v - delta) % N_swap): a_v * sign_bin(t, u)
                         for (u, v), a_v in bra.items()}
            assert corrected == {(u, u): 1 for u in range(N_swap)}
            for Kraus, ws in records:
                out_h = Counter()
                for x in ws:
                    u = 3 * x[0][0] + x[1][0]
                    out_h[tuple(K[star(x, i)] for i, K in enumerate(Kraus))] += corrected[u, u]
                assert out_h == Counter({(j,) * 4: 1 for j in range(L_out)})
                prob_h += F(sum(a * a for a in out_h.values()), W_swap * L_out * N_swap ** 5)
    assert all(frame[a_k, b_k] == W_swap * (a_k == b_k)
               for a_k, b_k in product(product(range(N_swap), repeat=2), repeat=2))
    assert prob_h == prob_dp

    # Q=8, b=1 coherent box protocol + exact qubit teleportation map
    for u, v in product(BITS, repeat=2):
        K_tel = [[0, 0], [0, 0]]
        for x, half_q in product(BITS, repeat=2):
            if half_q ^ x == v:
                rec = half_q ^ v
                K_tel[rec][x] += (-1) ** (u * x + u * rec)
        assert K_tel == [[1, 0], [0, 1]]
    Q_box, L_box = 8, 2
    centers = [(a, 4, 4, 4) for a in (4, 5)]
    B_ker = [(-1, 1), (1, -2), (1, 0), (0, 1)]
    seen = set()
    for center in centers:
        g = global_checks(center)
        box = {plus(center, [dot(row, y) for row in B_ker]): y
               for y in product(range(L_box), repeat=2)}
        decoders = [{star((x,), i): y for x, y in box.items()} for i in range(4)]
        assert all(len(K) == L_box ** 2 for K in decoders)
        out_b = Counter()
        for x in product(range(Q_box), repeat=4):
            if global_checks(x)[0] != g[0]:
                continue
            scores = score_vec((x,), (g,))
            total = sum(scores)
            assert total == sum(t * t for t in plus(global_checks(x), g, -1))
            assert sum(abs(t) for t in scores) < 4096
            if total % 4096 == 0 and star((x,), 0) in decoders[0]:
                assert x in box and x not in seen
                seen.add(x)
                out_b[tuple(K[star((x,), i)] for i, K in enumerate(decoders))] += 1
        assert out_b == Counter({(y,) * 4: 1 for y in box.values()})
    assert len(seen) == (Q_box // 4) * L_box ** 2

    # Recursive coherent-carry check (Section 3.3): 5-site, 9-site & unused-code wrap rejection
    def square_terms(terms):
        res = []
        for i, (x, S) in enumerate(terms):
            for j, (y, T) in enumerate(terms[i:], i):
                assert S & T
                res.append(((1 + (i != j)) * x * y, S & T))
        assert sum(x for x, _ in res) == sum(x for x, _ in terms) ** 2
        return res

    V5 = set(range(5))
    masks5 = [V5 - {i} for i in range(5)]
    E5 = {"".join(str(i) for i in sorted(S)): 1 for S in masks5}
    m5 = part_minima("01234", "01234", E5)
    assert m5[2] == 4 and part_deficit(m5, 4) == 1
    survivors5, carries5 = [], set()
    for x in product(range(-4, 4), repeat=5):
        terms = square_terms(list(zip(x, masks5)))
        digits = [(a % 8 if a >= 0 else -((-a) % 8), (1 if a >= 0 else -1) * (abs(a) // 8))
                  for a, _ in terms]
        low, high = map(sum, zip(*digits))
        assert low + 8 * high == sum(x) ** 2
        passed = [c for c in range(-15, 16) if ((low - 8 * c) ** 2 + (high + c) ** 2) % 65536 == 0]
        assert all((low - 8 * c) ** 2 + (high + c) ** 2 < 65536 for c in range(-15, 16))
        assert len(passed) == int(sum(x) == 0)
        if passed and set(x[:4]) <= {0, 1}:
            c, = passed
            for j, z_c in enumerate((-8 * c, c)):
                exp = square_terms([(a[j], S) for a, (_, S) in zip(digits, terms)] + [(z_c, V5)])
                assert sum(a for a, _ in exp) == 0
            survivors5.append(x[:4])
            carries5.add(c)
    assert len(set(survivors5)) == len(survivors5) == 16 and len(carries5) > 1
    assert F(len(survivors5), 8 ** 5 * 32) == F(1, 65536)

    V9 = set(range(9))
    terms9 = [(i - 4, V9 - {i}) for i in sorted(V9)]
    for _ in range(3):
        grouped = Counter()
        for a, S in square_terms(terms9):
            grouped[frozenset(S)] += a
        terms9 = [(a, S) for S, a in grouped.items()]
        assert sum(a for a, _ in terms9) == 0
    assert min(len(S) for _, S in terms9) == 1
    for t_ord, u in [(3, 7), (4, 5), (5, 4)]:
        l_rem = u ** t_ord - 2 * u - 1
        b1 = (l_rem + u ** (t_ord - 1) - 1) // u ** (t_ord - 1)
        widths = [l_rem // b1 + (i < l_rem % b1) for i in range(b1)]
        assert sum(widths) == l_rem and b1 <= u and max(widths) <= u ** (t_ord - 1)

    # Unused carry-code modular-wrap rejection
    def carry_score(x, y, codes):
        def digit(z, j):
            return (1 if z >= 0 else -1) * ((abs(z) >> j) & 1)
        cs = [0, codes[0] - 2, codes[1] - 2, 0]
        return sum((digit(x, j) + digit(y, j) + cs[j] - 2 * cs[j + 1]) ** 2 for j in range(3))

    def carry_project(x, y, codes):
        if max(codes) > 4:
            return False
        tot = carry_score(x, y, codes)
        assert 0 <= tot <= 116 < 128
        return tot % 128 == 0

    assert carry_score(4, 4, (6, 0)) == 128 and not carry_project(4, 4, (6, 0))
    for x, y in ((4, 4), (7, -7), (-3, 3), (0, 0), (-7, 6), (-7, -7)):
        acc = [carry_project(x, y, codes) for codes in product(range(8), repeat=2)]
        assert sum(acc) == int(x + y == 0)

    print("Sec. 2-3 mixed Q(i) SEP, DP/box/helper protocols, 5-site carries, 9-site locality, unused-code wrap")
    return out[0]


# ============================================================================
# 3. Section 4: Group bounds, pure Bell separations & helper thresholds
# ============================================================================

def check_helpers_and_bell():
    # Windmill & helper path invariance
    for g in (2, 3):
        t = "abcdef"[:2 * g]
        e = {a + "h": 1 for a in t}
        e.update({t[i:i + 2]: 1 for i in range(0, 2 * g, 2)})
        full = part_minima(t + "h", t + "h", e)
        term = part_minima(t + "h", t, e)
        assert term[2] == full[2] == 2
        assert part_deficit(term, 2) == g - 1
        assert part_deficit(full, F(3, 2)) == 0 and part_deficit(full, 2) == g
    path = unit_edges("ai ih bh ab ch dh cd")
    assert part_minima("abcdhi", "abcd", path) == part_minima(
        "abcdh", "abcd", unit_edges("ah bh ab ch dh cd"))

    # Three-group 3-independent-helper Bell family
    for g in (3, 4, 5, 8, 16):
        R0 = g + F(1, 2)
        S = g * R0 + F(1, 2) - 2 * g
        w = S / comb(g, 2)
        for b in range(1, g + 1):
            assert (b - 1) * R0 >= w * comb(b, 2)
            for nu in range(3):
                assert (R0 - nu) * b - w * comb(b, 2) >= (R0 - 1 if nu <= 1 else -F(1, 2))
        assert F(3, 2) + 3 * (R0 - 1) >= 2 * R0
        groups = [list(range(i * g, (i + 1) * g)) for i in range(3)]
        h_nodes = [3 * g + i for i in range(3)]
        edges = {pair: w for G in groups for pair in combinations(G, 2)}
        edges.update({(t, u): 1 for i, u in enumerate(h_nodes)
                      for j, G in enumerate(groups) if i != j for t in G})
        p_eq = [groups[0] + h_nodes[1:], [h_nodes[0], g]] + [[j] for j in range(g + 1, 3 * g)]
        assert part_cost(p_eq, edges) == (len(p_eq) - 1) * R0
        B_tot = sum(edges.values())
        assert B_tot == 3 * (2 * g + S)
        exp_nu = 3 * g + F(1, 2)
        assert exp_nu * R0 - B_tot == (g - F(5, 2)) / 2 > 0
        r_lo = B_tot / (3 * g + 1)
        at, ah = 2 + 2 * S / g - r_lo, 2 * g - 2 * r_lo / 3
        assert 3 * g * at + 3 * ah == B_tot - r_lo and min(at, ah) >= 0
        for nu in range(3):
            for j in range(1, g + 1):
                assert (r_lo - nu) * j - w * comb(j, 2) >= [r_lo, r_lo / 3, -r_lo / 3][nu]
        # Tight fractional cover for the single-terminal constraint system
        cover_sets = [{t} for t in range(3 * g)] + [
            set(G) | (set(h_nodes) - {h_nodes[i]}) for i, G in enumerate(groups)
        ]
        for v_node in range(3 * g + 3):
            assert sum(F(1, 2) for S_c in cover_sets if v_node in S_c) == 1
        cover_f = sum(
            F(1, 2) * sum(w_e for e, w_e in edges.items() if S_c.intersection(e))
            for S_c in cover_sets
        )
        assert cover_f == F(3, 2) * B_tot
        assert (F(len(cover_sets), 2) - 1) * r_lo == F(1, 2) * B_tot
        if g == 3:
            assert r_lo == F(33, 10) and B_tot / exp_nu == F(66, 19)

    # Complex Q(i) group rows with parallel helpers (AB, AB, BC, CA)
    ends = ((0, 1), (0, 1), (1, 2), (2, 0))
    ports = [[e for e, pair in enumerate(ends) if g in pair] for g in range(3)]
    K = 4
    dims = [2 ** len(p) for p in ports]
    budget = [K * d for d in dims]
    R_list = []
    for g, d in enumerate(dims):
        first = [[(i == y) * PHASE[(i * x + g + x) % 4] for y in range(K) for x in range(d)]
                 for i in range(K)]
        second = diag([PHASE[(i + g) % 4] for i in range(K)])
        assert mul(first, adj(first)) == scale(d, eye(K))
        rows = [[sum(first[i][y * d + x] * second[i][y] for y in range(K)) * F(1, 2)
                 for x in range(d)] for i in range(K)]
        assert any(isinstance(z, Z) and z.b for z in flat(rows))
        assert mul(rows, adj(rows)) == scale(F(d, 4), eye(K))
        assert K * K * norm2(rows[0]) == budget[g]
        R_list.append(rows)
    weights = (F(4, 5), F(3, 5))
    h_mat = mul(mul(U_MAT, diag(weights)), tr(H_MAT))
    assert norm2(flat(h_mat)) == 1 and rank_exact(h_mat) == 2
    pieces = list(product(BITS, repeat=len(ends)))
    labels3 = list(product(range(K), repeat=3))

    def port_index(x):
        return sum(v << j for j, v in enumerate(reversed(x)))

    def col_vec(g, pick):
        cs = [tr(U_MAT if ends[e][0] == g else H_MAT)[pick[e]] for e in ports[g]]
        v = [prod(c[b] for c, b in zip(cs, x)) for x in product(BITS, repeat=len(cs))]
        return [dot(row, v) for row in R_list[g]]

    cols_g = [{p: col_vec(g, p) for p in pieces} for g in range(3)]
    coeff_g = {p: prod(weights[b] for b in p) for p in pieces}
    phi = {}
    for x in product(BITS, repeat=8):
        px = tuple(port_index([x[2 * e + ends[e].index(g)] for e in ports[g]]) for g in range(3))
        phi[px] = prod(h_mat[x[2 * e]][x[2 * e + 1]] for e in range(4))
    assert norm2(phi.values()) == 1
    psi = [sum(v * prod(R_list[g][i[g]][x[g]] for g in range(3)) for x, v in phi.items())
           for i in labels3]
    assert psi == [sum(coeff_g[p] * prod(cols_g[g][p][i[g]] for g in range(3))
                       for p in pieces) for i in labels3]
    u_g = F(1, prod(dims) * 4 ** 4)
    p_g, hit_g = u_g * norm2(psi), u_g * sq(sum(psi[21 * i] for i in range(K))) / K
    kf_g = K * hit_g / p_g
    assert 0 < hit_g < p_g <= 1
    assert p_g * kf_g ** 6 <= prod(budget) and p_g ** 2 * kf_g ** 13 <= prod(budget) ** 2

    cut = 2
    P_proj = []
    for g in range(3):
        col = [[v] for v in cols_g[g][pieces[0]]]
        P_proj.append(mat_add(eye(K), mul(col, adj(col)), -1 / norm2(flat(col))))
        T_mat = mul(P_proj[g], R_list[g])
        bound2 = F(budget[g], cut ** 2)
        op_bound(T_mat, bound2)
        assert norm2(flat(T_mat)) <= cut * bound2
    low_cnt = high_cnt = 0
    for pick in pieces:
        l_vec = [2 ** i for i in pick]
        d_vec = [prod(l_vec[e] for e in pr) for pr in ports]
        proj = [tr(mul(P_proj[g], [[v] for v in cols_g[g][pick]]))[0] for g in range(3)]
        amp = coeff_g[pick] * sum(prod(v[i] for v in proj) for i in range(K))
        if min(d_vec) < cut:
            low_cnt += 1
            assert not amp
        else:
            high_cnt += int(bool(amp))
            assert prod(l_vec) ** 2 >= cut ** 3
            assert (sq(amp) * cut ** 6) ** 2 <= prod(budget) ** 2 * cut
    assert low_cnt and high_cnt

    # Local linear announcements, cover rounding, forest coupling, Fourier plane
    sets_cr = ["ABC", "ABh", "ACh", "BCh"]

    @lru_cache(None)
    def exp_labels(S):
        if not S:
            return F(0)
        pcs = [S.difference(a) for a in sets_cr if S.intersection(a)]
        delta = F(len(pcs), 3) - 1
        assert F(sum(map(len, pcs)), len(pcs)) == len(S) * delta / (1 + delta)
        val = 1 + F(sum(exp_labels(x) for x in pcs), len(pcs))
        assert val - 1 <= len(S) * delta
        return val

    assert exp_labels(frozenset("ABCh")) == 2 and exp_labels(frozenset("AB")) == F(3, 2)

    def check_linear(v, edges, announcements, r, D):
        t = "ABC"
        q = Counter(i for i, _ in announcements)
        m = len(edges)
        for u_sz in range(len(v) + 1):
            for S in combinations(v, u_sz):
                k = len(set(S) & set(t))
                b_val = [0, r, r + D, r + D][k]
                assert sum(q[i] for i in S) + b_val <= sum(bool(set(S) & set(e)) for e in edges)
        stars = {i: [j for j, e in enumerate(edges) if i in e] for i in v}
        assert all(set(row) <= set(stars[v_i]) for v_i, row in announcements)
        fibers = {}
        for x in product(BITS, repeat=m):
            syn = tuple(sum(x[j] for j in row) % 2 for _, row in announcements)
            fibers.setdefault(syn, []).append(x)
        assert len(fibers) == 2 ** sum(q.values())
        for fiber in fibers.values():
            assert len(fiber) == 2 ** (r + D)
            for S in ["A", "B", "C", "AB", "BC", "AC"]:
                loc = {tuple(x[j] for i in S for j in stars[i]) for x in fiber}
                assert len(loc) >= 2 ** (r + (len(S) == 2) * D)

    check_linear("ABCh", ["ABh", "BCh", "ACh"], [("h", (0, 1, 2))], 2, 0)
    check_linear("ABChk", ["Ah", "hk", "kB", "AC", "BC", "ABChk"],
                 [("h", (0, 1)), ("k", (1, 2))], 3, 1)
    check_linear("ABChki", ["Ah", "hk", "ki", "iB", "AC", "BC"],
                 [("h", (0, 1)), ("k", (1, 2)), ("i", (2, 3))], 2, 1)
    for i, j, k in product(BITS, repeat=3):
        amp = sum((-1) ** (i * x + j * y + k * (x ^ y)) for x, y in product(BITS, repeat=2))
        assert amp == 4 * (i == j == k)
    uv = [[2, 1, 0], [0, 1, 0], [0, 0, 2]]
    vw = [[1, 0, 1], [0, 2, 0], [0, 0, 2]]
    prob_tr = {(i, j, k): F(uv[i][j] * vw[j][k], 12) for i, j, k in product(range(3), repeat=3)}
    assert sum(prob_tr.values()) == 1
    for a in (0, 1):
        for fixed in (set(), {0}, {1, 2}):
            mean = sum(w * len(fixed | set(x[a:a + 2])) for x, w in prob_tr.items())
            targ = len(fixed) + sum(
                max(sum(w for x, w in prob_tr.items() if x[b] == i) for b in (a, a + 1))
                for i in set(range(3)) - fixed)
            assert mean == targ
    beta = [("A", 1), ("Ah", 2), ("B", 1), ("Bhk", 1), ("Bk", 1), ("C", 2), ("Ck", 1)]
    P_blk = dict(A="Ak", B="Bh", C="C")
    for n in range(1, 6):
        for edge in combinations("ABChk", n):
            E_s = set(edge)
            z_c = sum(w for s, w in beta if E_s <= set(s))
            t_c = sum(bool(E_s & set(b)) for b in P_blk.values())
            split = sum(w for s, w in beta if 0 < len(E_s & set(s) & set(P_blk[s[0]])) < n)
            assert split <= 3 * t_c - z_c
    print("Sec. 4   windmill, 12-site Bell (33/10..66/19), parallel Q(i) groups, forest covers")


# ============================================================================
# 4. Section 5: Crossed network family H_8(w)
# ============================================================================

def check_crossed():
    D, N = 4, 16
    labels = range(D)
    pairs = list(product(labels, repeat=2))
    # Non-real Q(i) H8 helper tensor + weighted crossing + four comparisons
    phi = {}
    for x, y, z, t in product(BITS, BITS, BITS, labels):
        a, ap = 2 * y + z, 2 * x + z
        word = (a, ap, ap, (t + y) % D, (t + 2 * x) % D, a)
        phi[word] = (HALF / 4) * PHASE[(y * z + x + t * y + z) % 4]
    assert norm2(phi.values()) == 1
    ranks = [rank_exact(flatten_dict(phi, S)) for S in ((3, 4), (0, 3, 5))]
    assert ranks == [4, 8]
    V = kron(eye(2), U_MAT)
    A, C = kron(eye(D), V), kron(eye(D), V)
    m_wt = {(i, b, (k + offset) % D): F(1, 2 ** offset)
            for i, (b, k) in enumerate(pairs) for offset in BITS}
    M_wt = {key: PHASE[(1 + sum(key)) % 4] * v for key, v in m_wt.items()}
    ell = {(b, u): max(1, sum(m_wt.get((i, b, u), 0) for i in range(N))) for b, u in pairs}
    h, cut = F(9, 4), F(2)
    for i in range(N):
        assert sum(m_wt.get((i, b, u), 0) * ell[b, u] for b, u in pairs) <= h
        assert sum(m_wt.get((i, b, u), 0) / ell[b, u] for b, u in pairs) <= h
    for b, u in pairs:
        assert sum(m_wt.get((i, b, u), 0) / ell[b, u] for i in range(N)) <= 1
    P_u = []
    for u in labels:
        G_u = scale(0, eye(D))
        for (i, b, v), mass in m_wt.items():
            if v == u:
                row = [V[i % D]]
                G_u = mat_add(G_u, mul(adj(row), row), mass / ell[b, u])
        assert mul(mul(V, G_u), adj(V)) == diag(
            [F(8, 3) if k == u else F(4, 3) if (k + 1) % D == u else 0 for k in labels])
        P_u.append(mul(adj([V[u]]), [V[u]]))
        assert adj(P_u[u]) == mul(P_u[u], P_u[u]) == P_u[u] and P_u[u] != tr(P_u[u])
    pieces = [{}, {}]
    for (i, b, u), coeff in M_wt.items():
        row = [V[i % D]]
        high = mul(row, P_u[u])
        for part, piece in zip((mat_add(row, high, -1), high), pieces):
            for ap, v in pairs:
                w = (b, ap, b, u, v, b)
                z = coeff * A[i][D * b + ap] * part[0][v]
                if z:
                    piece[w] = piece.get(w, 0) + z
    op_bound(flatten_dict(pieces[0], (0, 1, 2, 5)), h * cut)
    op_bound(flatten_dict(pieces[1], (0, 5, 3)), (h * D / cut) ** 2)
    a0, a1 = [sum(v * piece.get(w, 0) for w, v in phi.items()) for piece in pieces]
    assert 0 < sq(a0) <= ranks[0] * h * cut and 0 < sq(a1) <= ranks[1] * (h * D / cut) ** 2

    mask = [1 if a % 2 == ap % 2 else F(1, 2) for a, ap in pairs]
    JA = mul(A, diag(mask))
    B = diag([PHASE[(b + u) % 4] * (1 if b == u else F(3, 5)) for b, u in pairs])
    U2 = [[F(3, 5), F(4, 5) * I_UNIT], [F(4, 5) * I_UNIT, F(3, 5)]]
    assert mul(adj(U2), U2) == eye(2)
    Bp = mul(kron(eye(N // 2), U2),
             diag([PHASE[(1 + u) % 4] * (1 if b == u else F(4, 5)) for b, u in pairs]))
    for J in (JA, B, Bp, C):
        op_bound(J, 1)
    a2, b2, bp2, c2 = [norm2(flat(J)) for J in (JA, B, Bp, C)]
    helper_mass = F(1, 4 * 4 * 8 * 8)
    # Direct Born probabilities on all four comparison inputs (independent of q_ratio/ratio_a):
    # (1) all outer ports independent mixed; (2) B,B' classically tied;
    # (3) A's two Bell pairs restored, B,B' mixed; (4) A's Bell pairs restored, B,B' tied.
    p_hel_mix = helper_mass * sum(sq(z) for z in phi.values()) / D ** 6
    p_A_direct = sum(sq(JA[i][x]) for i in range(N) for x in range(N)) / N
    p_B_direct = sum(sq(B[i][x]) for i in range(N) for x in range(N)) / N
    p_Bp_direct = sum(sq(Bp[i][x]) for i in range(N) for x in range(N)) / N
    p_C_direct = sum(sq(C[i][x]) for i in range(N) for x in range(N)) / N
    p_BBp_direct = sum(
        sq(B[iB][x] * Bp[iBp][x])
        for x in range(N) for iB in range(N) for iBp in range(N)
    ) / N
    # Direct slice contraction for restored Alice Bell pairs across all (b,u,v,c)
    restored_direct = F(0)
    by_buvc = defaultdict(list)
    for (a, ap, b, u, v, c), z in phi.items():
        by_buvc[(b, u, v, c)].append((D * a + ap, z))
    for terms in by_buvc.values():
        for i in range(N):
            amp = sum(z * JA[i][xA] for xA, z in terms)
            restored_direct += sq(amp)
    p_helA_direct = helper_mass * restored_direct / (N * D ** 4)
    P1 = p_hel_mix * p_A_direct * p_B_direct * p_Bp_direct * p_C_direct
    P2 = p_hel_mix * p_A_direct * p_BBp_direct * p_C_direct
    P3 = p_helA_direct * p_B_direct * p_Bp_direct * p_C_direct
    P4 = p_helA_direct * p_BBp_direct * p_C_direct
    # Independent paper-formula normalization u_z, q_z, and ||(G_A \otimes I) phi||^2:
    mixed_norm = b2 * bp2 / N ** 2
    tied_norm = sum(norm2(col_b) * norm2(col_bp) for col_b, col_bp in zip(tr(B), tr(Bp))) / N
    q_ratio = tied_norm / mixed_norm
    assert q_ratio != 1
    Hmat = flatten_dict(phi, (0, 1))
    support = sorted({w[:2] for w in phi})
    used = [[row[D * a + ap] for a, ap in support] for row in JA]
    restored_mat = norm2(flat(mul(used, Hmat)))
    ratio_a = N * restored_mat / a2
    assert ratio_a != 1
    u0 = (helper_mass / D ** 6) * (a2 / N) * (b2 / N) * (bp2 / N) * (c2 / N)
    assert P1 == u0 <= 1
    assert P2 == u0 * q_ratio <= 1
    assert P3 == u0 * ratio_a <= 1
    assert P4 == u0 * q_ratio * ratio_a <= 1
    # Full 4-terminal output vector (including i_B != i_Bp) vs equal-output slice Pi_eq |psi>
    out = {}
    for (a, ap, b, u, v, c), z in phi.items():
        x = D * b + u
        xA, xC = D * a + ap, D * c + v
        for i in range(N):
            if not JA[i][xA]:
                continue
            for iB in range(N):
                if not B[iB][x]:
                    continue
                for iBp in range(N):
                    if not Bp[iBp][x]:
                        continue
                    for k in range(N):
                        if C[k][xC]:
                            y = (i, iB, iBp, k)
                            out[y] = out.get(y, 0) + z * JA[i][xA] * B[iB][x] * Bp[iBp][x] * C[k][xC]
    eq_slice = {y: val for y, val in out.items() if y[1] == y[2]}
    assert 0 < norm2(eq_slice.values()) < norm2(out.values())
    # Verify M_{j,x} = B[j][x]*Bp[j][x] reproduces Pi_eq |psi> identically and preserves GHZ overlap
    out_M = {}
    for (a, ap, b, u, v, c), z in phi.items():
        x = D * b + u
        xA, xC = D * a + ap, D * c + v
        for i in range(N):
            if not JA[i][xA]:
                continue
            for j in range(N):
                m_jx = B[j][x] * Bp[j][x]
                if not m_jx:
                    continue
                for k in range(N):
                    if C[k][xC]:
                        y = (i, j, j, k)
                        out_M[y] = out_M.get(y, 0) + z * JA[i][xA] * m_jx * C[k][xC]
    assert {k: v for k, v in out_M.items() if v} == {k: v for k, v in eq_slice.items() if v}
    scalar2 = helper_mass / D ** 6
    p_c = scalar2 * norm2(out.values())
    hit_c = scalar2 * sq(sum(out.get((i,) * 4, 0) for i in range(N))) / N
    hit_eq = scalar2 * sq(sum(eq_slice.get((i,) * 4, 0) for i in range(N))) / N
    assert hit_c == hit_eq and 0 < hit_c <= p_c <= 1
    f_c = hit_c / p_c
    eta6 = F(ranks[0] ** 2 * ranks[1] * D ** 2, N ** 3)
    assert eta6 == F(1, 2) and p_c ** 3 * f_c ** 11 <= eta6 and (p_c * f_c ** 5) ** 6 * D <= 1

    # Partition invariants, six trees, Nilsson Bell-basis words & time-sharing
    for copies in (1, 2, 3):
        T_s = "AC" + "BDE"[:copies]
        outer = ["Ar", "As", T_s[2:] + "s", T_s[2:] + "q", "Cp", "Cr"]
        for w in (F(3, 2), F(2), F(3)):
            edges = dict.fromkeys(outer, 2)
            edges.update(ps=1, qr=1, rs=1, pq=w)
            M_p = part_minima(T_s + "rspq", T_s, edges)
            assert M_p[2] == 4 and min(F(v, t - 1) for t, v in M_p.items() if t > 1) == min(4, 3 + w / 2)
            assert part_deficit(M_p, 4) == max(0, 2 - w)
    loads = Counter()
    trees = ["rs Ar Bs Cr", "rs As Bs Cr", "rq Ar Bq Cr", "rq qp Ar Bq Cp",
             "sp As Bs Cp", "sp pq As Bq Cp"]
    for j, words_t in enumerate(trees + ["Ar Cr", "As Bs", "Cp pq Bq"]):
        S_v = set(words_t.replace(" ", ""))
        es = words_t.split()
        assert len(S_v) == len(es) + 1 and len(S_v & set("ABC")) == (3 if j < 6 else 2)
        seen = {es[0][0]}
        for _ in range(len(es)):
            seen.update(v for e in es if seen.intersection(e) for v in e)
        assert seen == S_v
        for e in es:
            loads["".join(sorted(e))] += F(1, 2)
    assert loads == dict(Ar=2, As=2, Bs=2, Bq=2, Cp=2, Cr=2, pq=F(3, 2), ps=1, qr=1, rs=1)
    bell_words = []
    for lbls in product(range(4), repeat=3):
        a_b, b_b = zip(*(divmod(z, 2) for z in lbls))
        amp = sum((-1) ** sum(a_b[i] * x[i - 1] for i in range(3))
                  for x in product(BITS, repeat=3)
                  if all(x[i - 1] ^ x[i] == b_b[i] for i in range(3)))
        if lbls[0] ^ lbls[1] ^ lbls[2]:
            assert amp == 0
        else:
            x0 = (b_b[0], b_b[0] ^ b_b[1], 0)
            assert amp * (-1) ** sum(a_b[i] * x0[i - 1] for i in range(3)) == 2
            bell_words.append(lbls)
    assert len(bell_words) == 16
    assert all(len({(z[i - 1], z[i]) for z in bell_words}) == 16 for i in range(3))
    for w in (F(3, 2), F(2), F(5, 2), F(3)):
        alpha = (w - F(3, 2)) / F(3, 2)
        assert 3 * alpha + F(3, 2) * (1 - alpha) == w
        assert (1 - alpha) / 2 == (3 - w) / 3
        assert 4 * alpha + F(15, 4) * (1 - alpha) == 4 - (3 - w) / 6
    print("Sec. 5   H8(w) Q(i) crossing (4,8), 4 comparisons, 6 Steiner trees, Nilsson Bell sums")


# ============================================================================
# 5. Section 6: Private states, CKA conversion, catalysts & GHZ error correction
# ============================================================================

def check_private_and_catalysts():
    # Nonlocal twists, entangled shields, degenerate marginal & controlled Fourier erasure
    twists, vectors, lengths = [], [], [3, 4]
    for i, rot in enumerate((H_MAT, U_MAT)):
        W = eye(4)
        for a, b in product(BITS, repeat=2):
            W[3 * a][3 * b] = rot[a][b]
        W = mul(kron(U_MAT, eye(2)), W)
        assert mul(adj(W), W) == eye(4)
        twists.append(W)
        v = [lengths[i] * x for x in tr(W)[0]]
        V_sh = [v[:2], v[2:]]
        assert norm2(v) == lengths[i] ** 2 and rank_exact(V_sh) == 2
        vectors.append(V_sh)
    assert mul(vectors[0], adj(vectors[0])) == scale(F(9, 2), eye(2))

    def privacy(gates):
        iso = scale(HALF, gates[0] + gates[1])
        assert mul(adj(iso), iso) == eye(4)
        proj = mul(iso, adj(iso))
        return norm2(flat(mul(proj, tr([flat(vectors[0]) + flat(vectors[1])]))))

    target = F(sum(lengths) ** 2, 2)
    assert privacy(twists) == target
    assert 0 < privacy([twists[0], mul(twists[1], kron(U_MAT, eye(2)))]) < target

    first_b = [mul(adj(U_MAT), H_MAT), mul(U_MAT, H_MAT)]
    total = 0
    for j in BITS:
        amps = []
        for i, V_sh in enumerate(vectors):
            v = mul([adj(first_b[i])[j]], V_sh)[0]
            x, y = [a / (HALF * lengths[i]) for a in v]
            eigen = [[x, -y.conjugate()], [y, x.conjugate()]]
            second = scale(PHASE[i + j], mul(eigen, H_MAT))
            assert mul(second, adj(second)) == eye(2)
            amp = [dot(row, v) for row in adj(second)]
            assert all(sq(z) == F(lengths[i] ** 2, 4) for z in amp)
            amps.append(amp)
        for k in BITS:
            corr = [a[k] * PHASE[i + j] for i, a in enumerate(amps)]
            assert corr == [F(n, 2) for n in lengths]
            total += sq(sum(corr)) / 2
    assert total == target

    # Helper real-sign fourth moments (h=1,2,3), complex (1,i) check & uniform subset decomposition
    for h in (1, 2, 3):
        amps_h = [3 * prod(s[::2]) + 4 * prod(s[1::2]) for s in product((-1, 1), repeat=2 * h)]
        assert sum(t * t for t in amps_h) == 25 * len(amps_h)
        assert sum(t ** 4 for t in amps_h) <= 3 ** h * 625 * len(amps_h)

    def re_ip(u, v):
        return sum(((Z() + x).conjugate() * y for x, y in zip(u, v)), Z()).a

    assert sq(1 + I_UNIT) ** 2 == 4
    for v1, v2, expected in (([1], [I_UNIT], F(4)), ([1, I_UNIT], [1, I_UNIT], F(32))):
        mom4 = F(
            sum(norm2([z1 * a + z2 * b for a, b in zip(v1, v2)]) ** 2
                for z1, z2 in product((-1, 1), repeat=2)),
            4,
        )
        formula = (norm2(v1) + norm2(v2)) ** 2 + 4 * re_ip(v1, v2) ** 2
        assert mom4 == formula == expected <= 3 * (norm2(v1) + norm2(v2)) ** 2
    clipped = [min(x, F(1, 2)) for x in (F(3, 4), F(1, 4), F(1, 4))]
    assert all(sum(F(i in S, 4) for S in ((0, 1), (0, 2))) == x for i, x in enumerate(clipped))

    # Entangled 4-party catalyst reused across j=1,2,3 runs + consumable counterexamples
    words4 = list(product(BITS, repeat=4))
    L_cat = len(words4)
    tau = {(0,) * 4: F(3, 5), (1,) * 4: Z(F(12, 25), F(16, 25))}
    assert norm2(tau.values()) == 1
    branch = {}
    for w in words4:
        a, b, h_c, k_c = w
        row = []
        for x, y in product(BITS, repeat=2):
            row.append(((-1) ** (a * x) * PHASE[-x - y]) * ((-1) ** (b * y))
                       * (HALF * PHASE[x] * (-1) ** (h_c * x))
                       * (HALF * PHASE[y] * (-1) ** (k_c * y)) / 4)
        branch[w] = row
    assert branch[(0,) * 4] == branch[(1,) * 4] == [I_UNIT / 8] * 4
    swap_p = F(1, 16)
    overlap = [[prod(adj(H_MAT)[z][a] for z, a in zip(read, w)) for w in words4]
               for read in words4]
    assert mul(adj(overlap), overlap) == eye(L_cat)
    for j in (1, 2, 3):
        K_j = 4 ** j
        rep = {w: [prod(branch[w][i] for i in x) for x in product(range(4), repeat=j)]
               for w in words4}
        hits = []
        for read in overlap:
            rows = [sum(read[words4.index(w)] * c * rep[w][i] for w, c in tau.items())
                    for i in range(K_j)]
            hits.append(sq(sum(rows)) / K_j)
            assert hits[-1] == norm2(rows)
            assert hits[-1] <= sum(sq(a * sum(rep[w])) / K_j for a, w in zip(read, words4))
        assert len(set(hits)) == 2 and sum(hits) == swap_p ** j
        assert sum(hits) * K_j ** 2 == (swap_p * 16) ** j <= 16 ** j
        assert sum(hits) * F(K_j, L_cat) ** 2 <= 16 ** j

    K_c = 2 ** 21
    assert K_c ** 30 * 4 > (K_c ** 4) ** 6 * 16 ** 30 and F(K_c, K_c ** 4) ** 30 * 4 <= 16 ** 30
    assert K_c ** 7 > (K_c ** 3 * 64) ** 2 and F(K_c, K_c ** 3) ** 7 <= 64 ** 2
    for l_v in (2, 3, 4):
        log_L = 2 ** (2 ** l_v)
        n_v = log_L ** 2
        assert 1 + log_L < n_v and (n_v // l_v) // l_v >= l_v
        assert (1 - F(1, l_v)) ** l_v <= F(1, 2)
        assert 1 - (1 - F(1, l_v ** 2)) ** l_v <= F(1, l_v)

    # Two-stage GHZ offset and inverse-transpose phase correction over F_2^9
    S_ec = [[1, 1, 0], [0, 1, 1], [0, 1, 0]]
    S_inv = [[1, 0, 1], [0, 0, 1], [0, 1, 1]]
    assert [[x % 2 for x in row] for row in mul(S_ec, S_inv)] == eye(3)

    def act_f2(A_m, x):
        return tuple(dot(row, x) % 2 for row in A_m)

    cands = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    dec = {act_f2(S_ec, x)[:2]: act_f2(S_ec, x)[2] for x in cands}
    assert len(dec) == 4
    for pos in range(9):
        err = [int(i == pos) for i in range(9)]
        phase_suf = []
        for beg in (0, 3, 6):
            e_blk = err[beg:beg + 3]
            y_blk = act_f2(S_ec, e_blk)
            assert y_blk[2] ^ dec[y_blk[:2]] == 0
            phase_suf.append(act_f2(tr(S_inv), e_blk)[2])
        ph_lbl = act_f2(S_ec, phase_suf)
        assert ph_lbl[2] ^ dec[ph_lbl[:2]] == 0
    print("Sec. 6   nonlocal-twist shield erasure, sign 4-moments, catalyst reuse, GHZ decoder")


# ============================================================================
# 6. Section 7: Quantitative cut pencils, leaf literal-cut & triangle filters
# ============================================================================

def check_finite_cuts_and_triangle(triangle_branch):
    # Q(i) K=5 pencil with a rank-at-most-one hyperplane and three singular-value tests
    K = 5
    x_v = [[I_UNIT * HALF], [HALF]]
    Q_m = mat_add(eye(2), mul(x_v, adj(x_v)), -1)
    Y_t = [scale(0, eye(K)) for _ in range(K)]
    for i, j in product(BITS, repeat=2):
        Y_t[i][j][j] = Q_m[j][i]
    Y_t[2][2][3] = I_UNIT
    E_m = [[int(i == j == k) - Y_t[i][j][k] for j, k in product(range(K), repeat=2)]
           for i in range(K)]
    gram = mul(adj(tr(E_m)), tr(E_m))
    V_m = [eye(K)[2], [I_UNIT * HALF, HALF, 0, 0, 0], eye(K)[3], eye(K)[4],
           [HALF, I_UNIT * HALF, 0, 0, 0]]
    assert mul(adj(V_m), V_m) == eye(K)
    betas2 = [2, 1, 1, 1, 0]
    assert mul(mul(adj(tr(V_m)), gram), tr(V_m)) == diag(betas2)
    delta = K - 2
    for j, z in enumerate(([I_UNIT, 1, -I_UNIT, I_UNIT, -1],
                           [I_UNIT, 1, 0, -I_UNIT, I_UNIT],
                           [0, 0, 0, I_UNIT, 1])):
        assert z[0] == I_UNIT * z[1] and sum(sq(a) == 1 for a in z) >= K - 1 - j
        assert all(not dot(row, z) for row in adj(tr(V_m))[:j])
        actual = [dot(row, z) for row in tr([flat(y) for y in Y_t])]
        assert rank_exact([actual[k:k + K] for k in range(0, K * K, K)]) <= 1
        err = [dot(row, z) for row in tr(E_m)]
        assert delta - j <= norm2(err) <= K * betas2[j]
    assert 2 * K * norm2(flat(E_m)) >= delta * (delta + 1)

    # Non-real Bell-triangle branch cut gap (7.2)
    A_t = mul(diag([F(3, 5), F(4, 5), 0, F(5, 13)]), kron(U_MAT, H_MAT))
    bra = [I_UNIT, 1, 0, 0]
    X_b = mul([bra], A_t)[0]
    assert rank_exact([X_b[:2], X_b[2:]]) == 1
    Yz = [dot(bra, triangle_branch[i::16]) for i in range(16)]
    assert rank_exact([Yz[i:i + 4] for i in range(0, 16, 4)]) == 2
    f_tri = sq(sum(triangle_branch[21 * i] for i in range(4))) / (4 * norm2(triangle_branch))
    assert 1 - f_tri >= F(1, 32) + F(1, 32)

    # Three-block bound & leaf literal-cut counterexample (Theorem 5(b))
    for s in (2, 4, 8, 16):
        Ks = s * s
        Ms = min((s - j) ** 2 + s * j for j in range(s + 1))
        assert Ms == 3 * Ks // 4
        assert sum(F(Ks - Ms - j, Ks * Ks) for j in range(Ks - Ms)) == F(1, 32) + F(1, 8 * Ks)

    def pair_masks(ws, alpha):
        P_m = [set((w[i], w[j]) for w in ws) for i, j in [(0, 1), (0, 2), (1, 2)]]
        assert all(len(u) == len(ws) for u in P_m)
        return {(x, y, z) for x, y in P_m[0] for z in range(alpha)
                if (x, z) in P_m[1] and (y, z) in P_m[2]}

    ternary = {(i, (i + d) % 3, (i + 2 * d) % 3) for i in range(3) for d in (1, 2)}
    assert pair_masks(ternary, 3) == ternary and len(ternary) == 6
    assert 3 ** 12 <= 2 ** 20 and 6 ** 12 > 2 ** 31
    m_leaf = part_minima("ABCD", "ABCD", dict(AB=20, AC=20, BC=20, AD=31))
    assert m_leaf[2] == 31 and part_deficit(m_leaf, 30) == 0 and part_deficit(m_leaf, 31) == 2

    # Behrend sphere mask, cyclic degeneration leakage & Latin-square signed cancellations
    P_beh = {1 + a + 6 * b for a, b in product(range(3), repeat=2) if a * a + b * b == 5}
    assert P_beh == {9, 14}
    w_beh = {(x, x + d, x + 2 * d) for x in range(36) for d in P_beh}
    assert pair_masks(w_beh, 144) == w_beh and F(len(w_beh), 144 ** 3) == F(1, 41472)

    s_d, g_d = 8, 12
    S_d = {(x, y): (x - 4) ** 2 + 2 * (x - 4) * (y - 4)
           for x, y in product(range(s_d), repeat=2) if 0 <= g_d - x - y < s_d}
    m_min = min(S_d.values())
    assert m_min <= -s_d * s_d // 4 + s_d
    hist = Counter()
    for (x, y), z in product(S_d, range(s_d)):
        if (y, z) in S_d and (z, x) in S_d:
            pw = S_d[x, y] + S_d[y, z] + S_d[z, x] - 3 * m_min
            assert pw == (x + y + z - g_d) ** 2 - 3 * m_min
            hist[pw] += 1
    assert hist[-3 * m_min] == len(S_d) and hist[1 - 3 * m_min] > 0
    eps = F(1, 2)
    p_deg = sum((n * eps ** (2 * j) for j, n in hist.items()), F(0)) / s_d ** 3
    diag_sum = sum(
        (eps ** (S_d[x, y] + S_d[y, g_d - x - y] + S_d[g_d - x - y, x] - 3 * m_min)
         for x, y in S_d),
        F(0),
    )
    pf_deg = diag_sum * diag_sum / (len(S_d) * s_d ** 3)
    assert pf_deg == F(len(S_d), s_d ** 3) * eps ** (-6 * m_min)
    assert 0 < pf_deg < p_deg < 1

    q_lat = 4
    triples = [(x, y, (x + y) % q_lat) for x, y in product(range(q_lat), repeat=2)]
    for coeff in (-1, 2):
        T_lat = Counter()
        for tag in (0, 1):
            A_l, B_l, C_l = {}, {}, {}
            for i, (x, y, z) in enumerate(triples):
                x, y, z = x + tag * q_lat, y + tag * q_lat, z + tag * q_lat
                A_l[x, y] = B_l[x, z] = C_l[y, z] = i
            for (x, y), i in A_l.items():
                for z0 in range(q_lat):
                    z = z0 + q_lat * tag
                    T_lat[i, B_l[x, z], C_l[y, z]] += (coeff if tag else 1)
        assert sum(v * v for v in T_lat.values()) == q_lat ** 3 * (1 + coeff) ** 2
        assert sum(T_lat[i, i, i] ** 2 for i in range(q_lat * q_lat)) == q_lat ** 2 * (1 + coeff) ** 2
    print("Sec. 7   Q(i) K=5 pencil, F<=31/32, leaf 31 bits, Behrend/degen leakage/Latin")


if __name__ == "__main__":
    check_sparse_psd_ranks()
    tri_branch = check_sep_and_protocols()
    check_helpers_and_bell()
    check_crossed()
    check_private_and_catalysts()
    check_finite_cuts_and_triangle(tri_branch)
    print("PASS")
