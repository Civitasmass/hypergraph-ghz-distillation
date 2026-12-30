"""
Standalone exact rational and Gaussian-rational verification script for:
  Jing Qian, "Simultaneous subspace intersection ranks on affine Hermitian
  positive semidefinite slices, iterated Dilworth truncation, and
  exposed-face completion" (December 30, 2026).

Scope and contract:
  - Uses only the Python 3.9+ standard library with exact arithmetic over Z, Q,
    Q(i), and F_P (zero floating-point operations).
  - Recomputes the following finite certificates cited in Sections 2--6:
      1. Eighteen integer sparse Gram constructions on 15 hypergraph/graph star
         topologies, exact zero patterns, complementary d-minor rank
         certificates, exact check ranks matching partition upper bounds,
         modular relation checks modulo P=1000003, exact Q independence on
         scout and K4, and nontrivial exact Q relation identities on Fano
         (r=2) and two disjoint triangles of pair stars.
      2. Exact rational Schur-complement tangent curve: rank 2, PSD
         factorization and sparsity at four rational parameters, exact
         derivative D and exact second derivative H''(0) = 10 I_2 at t = 0,
         and nonlinearity at t = 1/7.
      3. Complex 6-vertex graph witness (K_6 - {12}) and non-real
         unitary-rotated affine Hermitian slice witness over Q(i): all 31
         nonempty subfamilies in each of the two arrangements against
         D_2 f = D_1(D_1 f), zero-row orthogonality on every frame, exact Q(i)
         Hermitian relation identity sum_i a_i z_i^* = 0 on the first three
         subspaces in each arrangement (1 relation x 4 annihilators), and
         open-neighborhood frame spanning at all 6 vertices for the original
         graph.
      4. Boundary and edge-case witnesses: K_3 disjoint-union K_1
         (transversality without (G), singular isolate-last N^*N, and one
         non-real Gaussian-rational projected perturbation), nonchordal
         complex C_4 exposed-face unique PSD completion (open-neighborhood
         spanning and rank-4 recovery system), non-openness on K_3 without
         transversality (comparing restricted kernel ranks at 0 and 1/100),
         and non-uniqueness at r = m on noncomplete graphs (with explicit PSD
         factorizations).
      5. Exhaustive verification over all 128 subsets of F_2^3 \ {0} for the
         lifted Fano polymatroid f = u_1 + rank_{F_2}, its truncations
         D_1 f = rank_{F_2}, D_1 D_1 f = D_2 f, D_1 D_2 f = D_3 f, and the
         exact linear-algebraic non-realizability obstruction over Q.
  - Refuses to run with assertions disabled (-O).
  - Run from this directory:
      python3 -B verify_paperB.py
    Expected exit code: 0, ending with a final line "PASS".
"""
from fractions import Fraction as F
from itertools import combinations, product
from math import gcd

if not __debug__:
    raise RuntimeError("Run with assertions enabled (do not pass -O)")

P = 1000003


class GaussQ:
    """Exact Gaussian rational a + b*i in Q(i)."""
    __slots__ = ("a", "b")

    def __init__(self, a=0, b=0):
        if isinstance(a, GaussQ):
            self.a, self.b = a.a, a.b
        else:
            self.a, self.b = F(a), F(b)

    def __add__(self, other):
        if isinstance(other, GaussQ):
            return GaussQ(self.a + other.a, self.b + other.b)
        return GaussQ(self.a + other, self.b)

    __radd__ = __add__

    def __neg__(self):
        return GaussQ(-self.a, -self.b)

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        if isinstance(other, GaussQ):
            return GaussQ(self.a * other.a - self.b * other.b,
                          self.a * other.b + self.b * other.a)
        return GaussQ(self.a * other, self.b * other)

    __rmul__ = __mul__

    def conj(self):
        return GaussQ(self.a, -self.b)

    def norm_sq(self):
        return self.a * self.a + self.b * self.b

    def __truediv__(self, other):
        o = other if isinstance(other, GaussQ) else GaussQ(other)
        d = o.norm_sq()
        assert d > 0
        num = self * o.conj()
        return GaussQ(num.a / d, num.b / d)

    def __pow__(self, exp):
        assert isinstance(exp, int) and exp >= 0
        res = GaussQ(1, 0)
        for _ in range(exp):
            res = res * self
        return res

    def __bool__(self):
        return bool(self.a or self.b)

    def __eq__(self, other):
        return not (self - other)


II = GaussQ(0, 1)


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def transpose(A):
    return [list(row) for row in zip(*A)]


def adjoint(A):
    return [[GaussQ(x).conj() for x in row] for row in transpose(A)]


def matmul(A, B):
    cols = transpose(B)
    return [[dot(row, col) for col in cols] for row in A]


def matadd(A, B, scale=1):
    return [[x + scale * y for x, y in zip(a, b)] for a, b in zip(A, B)]


def rref_mod(rows, n, prime=P):
    A = [[x % prime for x in row] for row in rows]
    pivots = []
    for j in range(n):
        k = len(pivots)
        i = next((r for r in range(k, len(A)) if A[r][j]), None)
        if i is None:
            continue
        A[k], A[i] = A[i], A[k]
        inv = pow(A[k][j], -1, prime)
        A[k] = [inv * x % prime for x in A[k]]
        for r, row in enumerate(A):
            if r != k and row[j]:
                A[r] = [(x - row[j] * y) % prime for x, y in zip(row, A[k])]
        pivots.append(j)
    return A[:len(pivots)], pivots


def nullspace_mod(rows, n, prime=P):
    R, pivots = rref_mod(rows, n, prime)
    basis = []
    for j in range(n):
        if j not in pivots:
            v = [0] * n
            v[j] = 1
            for i, p in enumerate(pivots):
                v[p] = -R[i][j] % prime
            basis.append(v)
    return basis


def rref_field(rows, n, zero_elem):
    """Exact RREF over Q (zero_elem=F(0)) or Q(i) (zero_elem=GaussQ(0))."""
    conv = (lambda x: x if isinstance(x, type(zero_elem)) else type(zero_elem)(x))
    A = [[conv(x) for x in row] for row in rows]
    pivots = []
    for j in range(n):
        k = len(pivots)
        i = next((r for r in range(k, len(A)) if A[r][j]), None)
        if i is None:
            continue
        A[k], A[i] = A[i], A[k]
        piv = A[k][j]
        A[k] = [x / piv for x in A[k]]
        for r, row in enumerate(A):
            if r != k and row[j]:
                factor = row[j]
                A[r] = [x - factor * y for x, y in zip(row, A[k])]
        pivots.append(j)
    return A[:len(pivots)], pivots


def rank_Q(A):
    if not A or not A[0]:
        return 0
    return len(rref_field(A, len(A[0]), F(0))[1])


def nullspace_Q(A, n=None):
    if n is None:
        n = len(A[0])
    R, pivots = rref_field(A, n, F(0))
    basis = []
    for j in range(n):
        if j not in pivots:
            v = [F(0)] * n
            v[j] = F(1)
            for i, p in enumerate(pivots):
                v[p] = -R[i][j]
            basis.append(v)
    return basis


def rank_C(A):
    if not A or not A[0]:
        return 0
    return len(rref_field(A, len(A[0]), GaussQ(0))[1])


def nullspace_C(A, n=None):
    if n is None:
        n = len(A[0])
    R, pivots = rref_field(A, n, GaussQ(0))
    basis = []
    for j in range(n):
        if j not in pivots:
            v = [GaussQ(0)] * n
            v[j] = GaussQ(1)
            for i, p in enumerate(pivots):
                v[p] = -R[i][j]
            basis.append(v)
    return basis


def partitions(seq):
    if not seq:
        yield ()
        return
    head, tail = seq[0], seq[1:]
    for p in partitions(tail):
        yield ((head,),) + p
        for j, block in enumerate(p):
            yield p[:j] + ((head,) + block,) + p[j + 1:]


def orthogonalize_int(x, basis):
    for y in basis:
        a, b = dot(y, y), dot(x, y)
        x = [a * u - b * v for u, v in zip(x, y)]
        g = gcd(*x)
        assert g > 0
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


def check_relation_mod(C, checks, owners, r):
    m = len(C)
    kernel = nullspace_mod(transpose(C), m)
    relations = nullspace_mod(transpose(checks), len(checks)) if checks else []
    assert len(kernel) == r
    ann = nullspace_mod(checks, m) if checks else [[int(i == j) for i in range(m)] for j in range(m)]
    for w in ann:
        Z = []
        for S in owners:
            system = [[v[j] for v in kernel] + [w[j]] for j in S]
            R, pivots = rref_mod(system, r)
            z = [row[-1] for row in R]
            assert len(pivots) == r
            assert all(dot(z, row[:-1]) % P == row[-1] for row in system)
            Z.append(z)
        for rel in relations:
            for col in transpose(Z):
                coeff = [a * b % P for a, b in zip(rel, col)]
                assert all(dot(coeff, row) % P == 0 for row in transpose(checks))


def check_relation_exact_Q(C, stars, r):
    """Verify relation identity sum_i a_i z_i^T = 0 exactly over Q on full bases."""
    m = len(C)
    d = len(C[0])
    kernel = nullspace_Q(transpose(C), m)
    assert len(kernel) == r
    checks, owners = [], []
    for S in stars:
        outside = [C[j] for j in range(m) if j not in S]
        local_u = nullspace_Q(outside, d) if outside else [[F(int(i == j)) for i in range(d)] for j in range(d)]
        local = [[dot([F(x) for x in col], u) for col in C] for u in local_u]
        assert len(local) == len(S) - r
        assert all(a[j] == 0 for a in local for j in range(m) if j not in S)
        assert all(dot(a, b) == 0 for a in local for b in kernel)
        checks.extend(local)
        owners.extend([S] * len(local))
    relations = nullspace_Q(transpose(checks), len(checks)) if checks else []
    ann = nullspace_Q(checks, m) if checks else [[F(int(i == j)) for i in range(m)] for j in range(m)]
    for w in ann:
        Z = []
        for S in owners:
            system = [[v[j] for v in kernel] + [w[j]] for j in S]
            R, pivots = rref_field(system, r, F(0))
            assert len(pivots) == r
            z = [row[-1] for row in R]
            assert all(dot(z, row[:-1]) == row[-1] for row in system)
            Z.append(z)
        for rel in relations:
            for col in transpose(Z):
                coeff = [a * b for a, b in zip(rel, col)]
                assert all(dot(coeff, row) == 0 for row in transpose(checks))
    return rank_Q(checks), len(relations), len(ann)


def rank_case(name, vertices, edge_list, r, witness, also_exact_Q=False, expected_exact_Q=None):
    # Rank lifting from F_P to Q: every star complement has at most d columns
    # and is independent mod P by extension to a certified d-minor (empty minor
    # when d = 0). Using those pivots over Q yields local kernel bases with
    # denominators prime to P reducing to the modular ones, so the nonzero
    # stacked h x h minor lifts to Q, while the partition gives the upper bound.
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
        assert len(rref_mod(cols, d)[1]) == d
    checks, owners = [], []
    for S in stars.values():
        outside = [C[j] for j in range(m) if j not in S]
        local = [[dot(col, u) % P for col in C] for u in nullspace_mod(outside, d)]
        assert len(local) == len(S) - r
        assert all(a[j] == 0 for a in local for j in range(m) if j not in S)
        checks.extend(local)
        owners.extend([S] * len(local))
    h = len(rref_mod(checks, m)[1])
    check_relation_mod(C, checks, owners, r)
    parts = witness.split()
    assert sorted("".join(parts)) == sorted(vertices)
    upper = sum(len(set.union(*(stars[v] for v in J))) - r for J in parts)
    assert h == upper, (name, h, upper)
    if also_exact_Q and r > 0:
        h_q, n_rel, n_ann = check_relation_exact_Q(C, list(stars.values()), r)
        assert h_q == h
        if expected_exact_Q is not None:
            assert (h_q, n_rel) == expected_exact_Q, (name, (h_q, n_rel), expected_exact_Q)
            if n_rel > 0:
                assert n_ann > 0
    print(f"  {name:23s} m={m:2} r={r} d={d:2} h={h:2} D={d - h}")


def check_graph_ranks():
    assert all(P % i for i in range(2, 1001))
    print("[1/5] Sparse integer Gram witnesses, complementary minors, partition ranks")
    k4 = list(combinations("0123", 2))
    k5 = list(combinations("01234", 2))
    k23 = list(product("01", "234"))
    fano = "012 034 056 135 146 236 245".split()
    rank_case("scout", "1234", "12 13 24 134".split(), 2, "1 2 3 4",
              also_exact_Q=True, expected_exact_Q=(1, 0))
    rank_case("K4", "0123", k4, 2, "0123",
              also_exact_Q=True, expected_exact_Q=(4, 0))
    rank_case("K4 at cut", "0123", k4, 3, "0 1 2 3")
    rank_case("K5", "01234", k5, 3, "0 1 2 3 4")
    rank_case("doubled C4", "0123", "01 12 23 30".split() * 2, 3, "0 1 2 3")
    rank_case("K2,3 helper topology", "01234", k23, 2, "0 1 2 3 4")
    rank_case("Fano", "0123456", fano, 2, "0123456",
              also_exact_Q=True, expected_exact_Q=(5, 2))
    rank_case("Fano at cut", "0123456", fano, 3, "0 1 2 3 4 5 6")
    for size in (3, 4):
        v = "01234567"[:2 * size]
        edges = [(v + v)[i:i + size] for i in range(len(v))]
        rank_case(f"cyclic {size}-uniform", v, edges, size - 1, v)
    rank_case("tight cut", "0123456", k4 + "45 56 64 04 15".split(), 2, "0123 4 5 6")
    rank_case("K5 tight cut", "01234567", k5 + "56 67 75 05 16".split(), 2, "01234 5 6 7")
    rank_case("full parallel", "0123", ["0123"] * 2, 2, "0123")
    rank_case("path at cut", "0123", "01 12 23".split(), 1, "0123")
    rank_case("disconnected", "0123", ["01", "23"], 0, "0123")
    rank_case("routed 12 via 5", "12345", "15 52 13 24 134".split(), 2, "1 2 3 4 5")
    edges = "Ar Ar Cr Cr As As BDs BDs Cp Cp BDq BDq pq pq ps qr rs".split()
    rank_case("eight sites", "ABCDrspq", edges, 3, "A BD C r s p q")
    rank_case("eight sites at cut", "ABCDrspq", edges, 4, "A B D C r s p q")

    # Exact Q relation identity on two disjoint triangles of pair stars with
    # nonconstant kernel vector b = (2, 3, 5, 7, 11, 13).
    b = [F(2), F(3), F(5), F(7), F(11), F(13)]
    owners = [(3 * g + i, 3 * g + (i + 1) % 3) for g in range(2) for i in range(3)]
    checks = [[F(int(k == i) - int(k == j)) / b[k] for k in range(6)] for i, j in owners]
    assert rank_Q(checks) == 4 and all(dot(row, b) == 0 for row in checks)
    rels = nullspace_Q(transpose(checks), 6)
    anns = nullspace_Q(checks, 6)
    assert len(rels) == 2 and len(anns) == 2
    for rel in rels:
        for w in anns:
            z = [w[i] / b[i] for i, _ in owners]
            assert all(w[j] == z[k] * b[j] for k, (_, j) in enumerate(owners))
            coeff = [a * d for a, d in zip(rel, z)]
            assert all(dot(coeff, col) == 0 for col in transpose(checks))
    print("  Exact Q checks: independence on scout & K4; nontrivial relations on Fano (r=2) and two-triangle bases")


def check_schur_tangent():
    print("[2/5] Exact rational Schur-complement tangent curve")
    X = [[F(1), F(1)], [F(1), F(-1)]]
    U = [[F(2), F(0)], [F(-1), F(3)]]
    V = [[F(1), F(0)], [F(0), F(-2)]]
    I2 = [[F(1), F(0)], [F(0), F(1)]]

    def blocks(H, Y, Z):
        return [a + b for a, b in zip(H, Y)] + [a + b for a, b in zip(transpose(Y), Z)]

    def curve(t):
        Y = matadd(X, U, t)
        Z = matadd(I2, V, t)
        inv = [[F(1) / Z[0][0], F(0)], [F(0), F(1) / Z[1][1]]]
        return blocks(matmul(matmul(Y, inv), transpose(Y)), Y, Z)

    S = curve(F(0))
    B = I2 + [[-x for x in row] for row in transpose(X)]
    assert matmul(S, B) == [[F(0), F(0)]] * 4
    D0 = blocks([[F(0), F(0)], [F(0), F(0)]], U, V)
    H = matmul(matmul(transpose(B), D0), B)
    D = blocks([[-x for x in row] for row in H], U, V)
    assert matmul(matmul(transpose(B), D), B) == [[F(0), F(0)]] * 2

    grid = [F(-1, 5), F(0), F(1, 7), F(1, 4)]
    values = []
    for t in grid:
        A = curve(t)
        assert A[2][3] == A[3][2] == 0 and A[2][2] > 0 and A[3][3] > 0
        W = [[A[i][j] / A[j][j] for j in (2, 3)] for i in range(4)]
        Z = [row[2:] for row in A[2:]]
        assert W[2:] == I2 and matmul(matmul(W, Z), transpose(W)) == A
        values.append([[x * (1 + t) * (1 - 2 * t) for x in row] for row in A])

    powers = [[t ** j for j in range(4)] for t in grid]
    coeff, coeff2 = [], []
    for t in grid:
        val, der, der2 = F(1), F(0), F(0)
        for u in grid:
            if u != t:
                inv = F(1) / (t - u)
                val, der, der2 = (
                    -u * val * inv,
                    (val - u * der) * inv,
                    (2 * der - u * der2) * inv,
                )
        coeff.append(der)
        coeff2.append(der2)
    assert [dot(coeff, p) for p in transpose(powers)] == [0, 1, 0, 0]
    assert [dot(coeff2, p) for p in transpose(powers)] == [0, 0, 2, 0]
    derivative = [[F(0)] * 4 for _ in range(4)]
    second_deriv_poly = [[F(0)] * 4 for _ in range(4)]
    for a, a2, A in zip(coeff, coeff2, values):
        derivative = matadd(derivative, A, a)
        second_deriv_poly = matadd(second_deriv_poly, A, a2)
    assert matadd(derivative, S) == D
    # Exact curvature at t = 0: P(t) = (1 - t - 2t^2) Sigma(t) gives
    # Sigma''(0) = P''(0) + 2 D + 4 S, with top-left block H''(0) = 2(U-XV)(U-XV)^T = 10 I_2.
    M_curv = matadd(U, matmul(X, V), -1)
    H_dd = matmul(M_curv, transpose(M_curv))
    H_dd = [[2 * x for x in row] for row in H_dd]
    ten_I2 = [[F(10), F(0)], [F(0), F(10)]]
    assert H_dd == ten_I2
    zero2 = [[F(0), F(0)], [F(0), F(0)]]
    sigma_dd = matadd(matadd(second_deriv_poly, D, 2), S, 4)
    assert sigma_dd == blocks(H_dd, zero2, zero2)
    assert curve(grid[2]) != matadd(S, D, grid[2])
    print("  Schur curve: rank 2, PSD & sparsity at 4 t, exact D, exact H''(0)=10 I_2, nonlinear at 1/7")


def check_hermitian_affine_and_completion():
    print("[3/5] Affine Hermitian slice, 31 subfamilies, D_1 D_1 = D_2, open-nbhd completion")
    labels = [GaussQ(1, 0), GaussQ(-1, 0), GaussQ(2, 0),
              GaussQ(3, 0), GaussQ(0, 4), GaussQ(5, -1)]
    C = [[z ** j for z in labels] for j in range(4)]
    Sigma = matmul(adjoint(C), C)
    assert Sigma == adjoint(Sigma)
    assert Sigma[0][1] == 0 and Sigma[1][0] == 0
    assert any(Sigma[i][j].b != 0 for i in range(6) for j in range(6))

    # All order-4 column subsets linearly independent over Q(i).
    cols_C = transpose(C)
    for S in combinations(range(6), 4):
        assert rank_C([cols_C[i] for i in S]) == 4

    B_cols = nullspace_C(C, 6)
    assert len(B_cols) == 2
    B = transpose(B_cols)  # 6 x 2 kernel frame
    assert all(x == 0 for row in matmul(Sigma, B) for x in row)

    # Open neighborhood frame spanning for G = K_6 - {0,1}.
    for i in range(6):
        open_nbr = [j for j in range(6) if j != i and {i, j} != {0, 1}]
        assert len(open_nbr) >= 2
        assert rank_C([B[j] for j in open_nbr]) == 2

    # Non-real Gaussian-rational unitary rotation on coordinates {2,3}.
    U = [[GaussQ(int(i == j)) for j in range(6)] for i in range(6)]
    U[2][2] = U[3][3] = GaussQ(F(3, 5), 0)
    U[2][3] = U[3][2] = GaussQ(0, F(4, 5))
    I6 = [[GaussQ(int(i == j)) for j in range(6)] for i in range(6)]
    assert matmul(adjoint(U), U) == I6

    # Perturb column 1 by adding column 0: fixes nonzero off-diagonal (0,1)
    # entry equal to 4; one of rows 0 and 1 vanishes on each frame.
    C1 = [row[:] for row in C]
    for row in C1:
        row[1] = row[1] + row[0]

    sets = [(0, 2, 3), (0, 3, 4), (0, 2, 4), (1, 3, 5), (1, 4, 5)]
    for idx, (V, Q) in enumerate([(C, I6), (C1, U)]):
        Gmat = matmul(adjoint(V), V)
        assert Gmat[0][1] == GaussQ(4 * idx, 0)
        Bv = transpose(nullspace_C(V, 6))
        assert len(Bv[0]) == 2
        checks = []
        frames = []
        for S in sets:
            Q_cols = transpose(Q)
            E = transpose([Q_cols[i] for i in S])  # 6 x 3 orthonormal frame
            assert any(all(x == 0 for x in E[j]) for j in (0, 1))
            T = matmul(adjoint(Bv), E)  # 2 x 3
            assert rank_C(T) == 2
            ker_T = transpose(nullspace_C(T, 3))  # 3 x 1
            J = matmul(E, ker_T)  # 6 x 1 basis of E_i cap ker B^*
            assert rank_C(J) == 1
            assert all(x == 0 for row in matmul(adjoint(Bv), J) for x in row)
            checks.append([J[row][0] for row in range(6)])
            frames.append(E)

        # Verify all 31 nonempty subfamilies against D_2 f and D_1(D_1 f).
        for size in range(1, len(sets) + 1):
            for I in combinations(range(len(sets)), size):
                r_actual = rank_C([checks[j] for j in I])

                def f_dim(block):
                    return len(set().union(*(sets[k] for k in block)))

                P_I = list(partitions(I))
                d2_val = min(sum(f_dim(b) - 2 for b in p) for p in P_I)

                def d1_val(block):
                    return min(sum(f_dim(sub) - 1 for sub in q) for q in partitions(block))

                iter_val = min(sum(d1_val(b) - 1 for b in p) for p in P_I)
                assert r_actual == d2_val == iter_val

        # Exact Hermitian relation identity sum_{i=0}^2 a_i z_i^* = 0 over Q(i).
        # w lies in (span L)^perp iff a_i^* w = 0 for each i, i.e., conj(L) w = 0.
        L = checks[:3]  # 3 x 6
        assert rank_C(L) == 2
        rels = nullspace_C(transpose(L), 3)
        L_conj = [[x.conj() for x in row] for row in L]
        anns = nullspace_C(L_conj, 6)
        assert len(rels) == 1 and len(anns) == 4
        assert all(x != 0 for x in rels[0])
        for w in anns:
            zs = []
            for E in frames[:3]:
                # Solve E^* B z_i = E^* w (consistent 3 x 2 system with two pivots).
                A_sys = matmul(adjoint(E), Bv)  # 3 x 2, rank 2
                rhs = matmul(adjoint(E), [[x] for x in w])  # 3 x 1
                aug = [a + [r_row[0]] for a, r_row in zip(A_sys, rhs)]
                R_mat, piv = rref_field(aug, 2, GaussQ(0))
                assert len(piv) == 2
                z_i = [R_mat[0][2], R_mat[1][2]]
                assert all(dot(a, z_i) == r_row[0] for a, r_row in zip(A_sys, rhs))
                zs.append(z_i)
            for rel in rels:
                # a_i = rel[i] * checks[i] satisfies sum_i a_i = 0.
                a_vecs = [[rel[i] * x for x in checks[i]] for i in range(3)]
                assert all(sum(a_vecs[i][k] for i in range(3)) == 0 for k in range(6))
                # W = sum_i a_i z_i^* (6 x 2) must be identically zero.
                for row_idx in range(6):
                    for col_idx in range(2):
                        entry = sum(a_vecs[i][row_idx] * zs[i][col_idx].conj() for i in range(3))
                        assert entry == 0
    print("  Graph witness and non-real affine slice: 31/31 subfamilies, exact Q(i) relations")


def check_edge_cases():
    print("[4/5] Edge cases: K3 + K1, complex C4 completion, boundary remarks")
    # 1. K_3 disjoint-union K_1, r = 1, sole star S_1 = {0,1,2}.
    C = [[GaussQ(1), GaussQ(0), GaussQ(1), GaussQ(0)],
         [GaussQ(0), GaussQ(1), GaussQ(1), GaussQ(0)],
         [GaussQ(0), GaussQ(0), GaussQ(0), GaussQ(1)]]
    Sigma = matmul(adjoint(C), C)
    assert rank_C(C) == 3 and Sigma[3] == [GaussQ(0), GaussQ(0), GaussQ(0), GaussQ(1)]
    B = [[GaussQ(1)], [GaussQ(1)], [GaussQ(-1)], [GaussQ(0)]]
    assert all(x == 0 for row in matmul(C, B) for x in row)
    assert rank_C(B[:3]) == 1 and 3 - rank_C(B[:3]) == 2
    assert rank_C([row[:3] for row in Sigma[:3]]) == 2  # singular N^*N when isolate is last

    # One non-real Gaussian-rational projected perturbation near C on K_3 + K_1.
    eps = GaussQ(F(1, 100), F(1, 200))
    tilde_cols = [
        [GaussQ(1) + eps, GaussQ(0), eps],
        [GaussQ(0), GaussQ(1) - eps, II * eps],
        [GaussQ(1), GaussQ(1) + eps, -eps],
        [eps, -II * eps, GaussQ(1) + eps],
    ]
    c4 = tilde_cols[3]
    c4_norm = sum(x.norm_sq() for x in c4)
    assert c4_norm > 0
    hat_cols = []
    for j in range(3):
        ip = sum(u.conj() * v for u, v in zip(c4, tilde_cols[j]))
        proj = [v - (ip / c4_norm) * u for u, v in zip(c4, tilde_cols[j])]
        hat_cols.append(proj)
    hat_cols.append(c4)
    C_hat = transpose(hat_cols)
    S_hat = matmul(adjoint(C_hat), C_hat)
    assert rank_C(C_hat) == 3
    assert S_hat[3][:3] == [GaussQ(0), GaussQ(0), GaussQ(0)]
    B_hat = transpose(nullspace_C(C_hat, 4))
    assert len(B_hat[0]) == 1 and B_hat[3][0] == 0 and rank_C(B_hat[:3]) == 1

    # 2. Complex nonchordal C_4 exposed-face unique PSD completion.
    C4 = [[GaussQ(1), GaussQ(F(3, 5)), GaussQ(0), GaussQ(0, F(4, 5))],
          [GaussQ(0), GaussQ(0, F(4, 5)), GaussQ(1), GaussQ(F(3, 5))]]
    frame = [[GaussQ(F(-3, 5)), GaussQ(0, F(-4, 5))],
             [GaussQ(1), GaussQ(0)],
             [GaussQ(0, F(-4, 5)), GaussQ(F(-3, 5))],
             [GaussQ(0), GaussQ(1)]]
    assert all(x == 0 for row in matmul(C4, frame) for x in row)
    G4 = matmul(adjoint(C4), C4)
    assert any(G4[i][j].b != 0 for i in range(4) for j in range(4))
    for i in range(4):
        assert G4[i][(i + 2) % 4] == 0
        # Open neighborhood N_{C_4}(i) = {i-1, i+1} spans C^2.
        assert rank_C([frame[(i - 1) % 4], frame[(i + 1) % 4]]) == 2
    for S in combinations(range(4), 2):
        assert rank_C([transpose(C4)[i] for i in S]) == 2
    # Linear recovery equations B_{i,:} DeltaH B_{j,:}^* = 0 on C_4 edges force DeltaH = 0.
    # Vectorize 2x2 matrix DeltaH as (h00, h01, h10, h11).
    eqs = []
    for i in range(4):
        for j in ((i - 1) % 4, (i + 1) % 4):
            bi, bj = frame[i], frame[j]
            eqs.append([bi[a] * bj[b].conj() for a in range(2) for b in range(2)])
    assert rank_C(eqs) == 4

    # 3. Non-openness on K_3 (m=3, r=1) without transversality:
    # Sigma = diag(1,1,0) gives dim(E_{0} cap im Sigma) = 1; rotating kernel to
    # (1/100, 0, 1)^T drops dim to 0.
    e0 = [[F(1)], [F(0)], [F(0)]]
    b_deg = [[F(0)], [F(0)], [F(1)]]
    b_rot = [[F(1, 100)], [F(0)], [F(1)]]
    assert rank_Q(matmul(transpose(b_deg), e0)) == 0  # dim U = 1
    assert rank_Q(matmul(transpose(b_rot), e0)) == 1  # dim U = 0

    # 4. At r = m, missing edge {0,1} allows distinct PSD completions with same
    # diagonal and remaining entries: diag(1,1) vs all-ones [[1,1],[1,1]].
    X1 = [[F(1), F(0)], [F(0), F(1)]]
    X2 = [[F(1), F(1)], [F(1), F(1)]]
    u = [[F(1)], [F(1)]]
    assert X2 == matmul(u, transpose(u)) and X1 == matmul(X1, transpose(X1))
    assert X1[0][0] == X2[0][0] and X1[1][1] == X2[1][1] and X1 != X2
    print("  All edge cases and completion certificates verified")


def check_dilworth_and_fano():
    print("[5/5] Iterated Dilworth truncation and binary Fano obstruction")
    ground = [(a, b, c) for a, b, c in product(range(2), repeat=3) if (a, b, c) != (0, 0, 0)]
    assert len(ground) == 7

    def rank_f2(subset):
        rows = [list(v) for v in subset]
        r = 0
        for j in range(3):
            p = next((i for i in range(r, len(rows)) if rows[i][j]), None)
            if p is None:
                continue
            rows[r], rows[p] = rows[p], rows[r]
            for i in range(r + 1, len(rows)):
                if rows[i][j]:
                    rows[i] = [x ^ y for x, y in zip(rows[i], rows[r])]
            r += 1
        return r

    all_subsets = [frozenset(S) for k in range(8) for S in combinations(ground, k)]
    rk2 = {S: rank_f2(S) for S in all_subsets}
    f_val = {S: (0 if not S else 1 + rk2[S]) for S in all_subsets}

    # Verify normalized, monotone, submodular on all 128 subsets (pairs checked by subsets).
    assert f_val[frozenset()] == 0
    for A in all_subsets:
        for x in ground:
            assert f_val[A] <= f_val[A | {x}]
            for y in ground:
                if x != y and x not in A and y not in A:
                    assert f_val[A | {x}] + f_val[A | {y}] >= f_val[A | {x, y}] + f_val[A]

    def dilworth(fn, r):
        out = {frozenset(): 0}
        for S in all_subsets:
            if not S:
                continue
            seq = tuple(sorted(S))
            out[S] = min(sum(max(fn[frozenset(b)] - r, 0) for b in p) for p in partitions(seq))
        return out

    D1f = dilworth(f_val, 1)
    D2f = dilworth(f_val, 2)
    D3f = dilworth(f_val, 3)
    D1D1f = dilworth(D1f, 1)
    D1D2f = dilworth(D2f, 1)
    for S in all_subsets:
        assert D1f[S] == rk2[S]
        assert D1D1f[S] == D2f[S]
        assert D1D2f[S] == D3f[S]

    # Check the exact Q-linear contradiction in the 7-line Fano realization proof.
    a, b, c = [F(1), F(0), F(0)], [F(0), F(1), F(0)], [F(0), F(0), F(1)]
    ab = [x + y for x, y in zip(a, b)]
    ac = [x + y for x, y in zip(a, c)]
    bc = [x - y for x, y in zip(b, c)]
    abc = [x + y + z for x, y, z in zip(a, b, c)]
    assert rank_Q([b, c, bc]) == 2 and rank_Q([ab, ac, bc]) == 2
    assert rank_Q([ab, c, abc]) == 2 and rank_Q([ac, b, abc]) == 2
    assert rank_Q([a, bc, abc]) == 3  # forces 2 = 0 if rank were 2
    print("  128/128 subsets: polymatroid axioms, D_1 f = rank_{F_2}, D_1 D_r = D_{r+1} for r=1,2 on this example, Fano contradiction")


if __name__ == "__main__":
    check_graph_ranks()
    check_schur_tangent()
    check_hermitian_affine_and_completion()
    check_edge_cases()
    check_dilworth_and_fano()
    print("PASS")
