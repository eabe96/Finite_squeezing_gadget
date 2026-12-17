from __future__ import annotations
import numpy as np
from scipy.special import erf
import sys

SQPI = np.sqrt(np.pi)

__all__ = ["SQPI", "GSum", "gkp", "normalised", "EC", "rho_L", "rho_L_direct",
           "pauli_frame", "Pq_exact", "widths", "stabilizer_density"]

# --------------------------------------------------------------------------- #
#  Exact "sum of Gaussians" algebra (complex centres, one shared width)        #
# --------------------------------------------------------------------------- #
class GSum:
    r"""sum_i A_i exp(-(q - mu_i)^2 / (2 s2)),  A_i, mu_i complex, s2 > 0 real."""

    __slots__ = ("A", "mu", "s2")

    def __init__(self, A, mu, s2):
        self.A = np.atleast_1d(np.asarray(A, dtype=complex))
        self.mu = np.atleast_1d(np.asarray(mu, dtype=complex))
        self.s2 = float(s2)

    def __len__(self):
        return len(self.A)

    def peak(self):
        """max_q |term(q)| for each term."""
        return np.abs(self.A) * np.exp(self.mu.imag ** 2 / (2 * self.s2))

    def prune(self, tol=1e-16):
        p = self.peak()
        k = p > tol * p.max()
        return GSum(self.A[k], self.mu[k], self.s2)

    def __call__(self, q):
        q = np.asarray(q, dtype=float)
        return (self.A[:, None]
                * np.exp(-(q[None, :] - self.mu[:, None]) ** 2 / (2 * self.s2))).sum(0)

    def scale(self, c):
        return GSum(self.A * c, self.mu, self.s2)

    def shift(self, d):
        """f(q) -> f(q + d)."""
        return GSum(self.A, self.mu - d, self.s2)

    def phase(self, k):
        """f(q) -> f(q) exp(i k q)."""
        m2 = self.mu + 1j * k * self.s2
        return GSum(self.A * np.exp((m2 ** 2 - self.mu ** 2) / (2 * self.s2)),
                    m2, self.s2)

    def conj(self):
        return GSum(np.conj(self.A), np.conj(self.mu), self.s2)

    def mul(self, other, tol=1e-16):
        s = self.s2 * other.s2 / (self.s2 + other.s2)
        d = self.mu[:, None] - other.mu[None, :]
        A = self.A[:, None] * other.A[None, :] * np.exp(-d ** 2 / (2 * (self.s2 + other.s2)))
        mu = (other.s2 * self.mu[:, None] + self.s2 * other.mu[None, :]) / (self.s2 + other.s2)
        return GSum(A.ravel(), mu.ravel(), s).prune(tol)

    def conv(self, other, tol=1e-16):
        s2 = self.s2 + other.s2
        pref = np.sqrt(2 * np.pi * self.s2 * other.s2 / s2)
        return GSum((self.A[:, None] * other.A[None, :] * pref).ravel(),
                    (self.mu[:, None] + other.mu[None, :]).ravel(), s2).prune(tol)

    def inner(self, other):
        """<self|other> = int conj(self) other dq."""
        s2 = self.s2 + other.s2
        pref = np.sqrt(2 * np.pi * self.s2 * other.s2 / s2)
        m1 = np.conj(self.mu)[:, None]
        m2 = other.mu[None, :]
        return (np.conj(self.A)[:, None] * other.A[None, :] * pref
                * np.exp(-(m2 - m1) ** 2 / (2 * s2))).sum()

    def ft(self, p):
        """Exact F[f](p) = (2 pi)^{-1/2} int f(q) e^{-i p q} dq, evaluated at p."""
        p = np.asarray(p, dtype=float)
        sig = np.sqrt(self.s2)
        return (sig * np.exp(-self.s2 * p ** 2 / 2)
                * (self.A[:, None] * np.exp(-1j * p[None, :] * self.mu[:, None])).sum(0))

    def bin_integral(self, lo, hi):
        """int_lo^hi f(q) dq for each (lo, hi) pair, summed over terms."""
        sig = np.sqrt(self.s2)
        lo = np.asarray(lo)[:, None]
        hi = np.asarray(hi)[:, None]
        val = sig * np.sqrt(np.pi / 2) * (
            erf((hi - self.mu[None, :]) / (np.sqrt(2) * sig))
            - erf((lo - self.mu[None, :]) / (np.sqrt(2) * sig)))
        return (self.A[None, :] * val).sum(axis=1)


def gkp(Delta, which, tol=1e-20):
    """|0^Delta> = exp(-Delta^2 n)|0_ideal>, unnormalised, as an exact GSum.

    which='u': position wavefunction (comb spacing 2 c sqrt(pi))
    which='v': momentum wavefunction (comb spacing   c sqrt(pi))
    """
    b = Delta ** 2
    c, kap = 1.0 / np.cosh(b), np.tanh(b)
    step = 2.0 if which == "u" else 1.0
    L = int(np.ceil(np.sqrt(2 * np.log(1 / tol) / (kap * np.pi)) / step)) + 2
    x = np.arange(-L, L + 1) * step * SQPI          # ideal lattice points
    return GSum(np.exp(-0.5 * kap * x ** 2), c * x, kap)


def normalised(g):
    return g.scale(1.0 / np.sqrt(g.inner(g).real))

# --------------------------------------------------------------------------- #
#  The error-correction round                                                  #
# --------------------------------------------------------------------------- #
class EC:
    """Steane-type GKP EC: ancilla squeezing `Delta`, data squeezing `Dp`."""

    def __init__(self, Delta, Dp=None, tol=1e-16):
        self.D = Delta
        self.Dp = Delta if Dp is None else Dp
        self.tol = tol
        self.c, self.kap = 1 / np.cosh(Delta ** 2), np.tanh(Delta ** 2)
        self.cp, self.kapp = 1 / np.cosh(self.Dp ** 2), np.tanh(self.Dp ** 2)
        self.u = normalised(gkp(Delta, "u"))        # ancilla position wf
        self.v = normalised(gkp(Delta, "v"))        # ancilla momentum wf
        self.up = normalised(gkp(self.Dp, "u"))     # data position wf
        k, kp = self.kap, self.kapp
        self.sh2 = k * kp / (k + kp)
        self.W2 = self.sh2 + k

    def psi(self, tq, tp):
        """Exact GSum for |psi(t_q,t_p)> of Eq. (*)."""
        chi = self.v.mul(self.up.shift(tq), self.tol)
        if tp != 0.0:
            chi = chi.phase(-tp)
        return self.u.conv(chi, self.tol).scale(1 / np.sqrt(2 * np.pi))

    def prob(self, tq, tp):
        g = self.psi(tq, tp)
        return float(g.inner(g).real)

    def prob_q(self, tq):
        """Marginal P_q(t_q) = int v(q)^2 u'(q+t_q)^2 dq (exact, cheap)."""
        a = self.v.mul(self.up.shift(tq), self.tol)
        return float(a.inner(a).real)

    def scan_tp(self, tq, tps, tol=1e-16):
        r"""P(t_q, t_p) for an array of t_p at fixed t_q, in one shot.

        Exact identity used (see module docstring):

            P = sqrt(pi) W exp(-Lambda t_p^2) sum_{IJ} c_IJ exp(i theta_IJ t_p)

        with Lambda = sigma_h^2 kappa / W^2 and t_p-independent c_IJ, theta_IJ:
        the t_p dependence is a Gaussian envelope times an almost-periodic
        function (periodic iff the ancilla and data lattices are commensurate,
        i.e. iff Delta = Delta').
        """
        chi = self.v.mul(self.up.shift(tq), tol)            # width^2 = sh2
        a = (chi.A[:, None] * self.u.A[None, :]).ravel() \
            * np.sqrt(2 * np.pi * self.sh2 * self.kap / self.W2) / np.sqrt(2 * np.pi)
        mc = np.broadcast_to(chi.mu.real[:, None], (len(chi), len(self.u))).ravel()
        m = (chi.mu.real[:, None] + self.u.mu.real[None, :]).ravel()
        k = np.abs(a) > tol * np.abs(a).max()
        a, m, mc = a[k], m[k], mc[k]
        R = m[None, :] - m[:, None]
        c = np.conj(a)[:, None] * a[None, :] * np.exp(-R ** 2 / (4 * self.W2))
        th = (mc[:, None] - mc[None, :]) + self.sh2 * R / self.W2
        k2 = np.abs(c) > tol * np.abs(c).max()
        c, th = c[k2], th[k2]
        tps = np.atleast_1d(np.asarray(tps, dtype=float))
        Lam = self.sh2 * self.kap / self.W2
        val = np.exp(-Lam * tps ** 2) * (c[:, None] * np.exp(1j * th[:, None] * tps[None, :])).sum(0)
        return np.sqrt(np.pi * self.W2) * val.real

    def lattice(self):
        """(ancilla syndrome spacing, data spacing, effective syndrome spacing).

        For Delta != Delta' the syndrome peaks are not on a lattice; to leading
        order they sit at j sqrt(pi) c_eff with the cross-weighted average

            c_eff = (kappa c' + kappa' c) / (kappa + kappa') ,

        i.e. the better-squeezed party sets the lattice.
        """
        ce = (self.kap * self.cp + self.kapp * self.c) / (self.kap + self.kapp)
        return self.c * SQPI, 2 * self.cp * SQPI, ce * SQPI


def widths(Delta, Dp=None):
    """(V_q, V_p, w_q^2, w_p^2, W^2) -- envelope and peak variances."""
    Dp = Delta if Dp is None else Dp
    k, kp = np.tanh(Delta ** 2), np.tanh(Dp ** 2)
    return (0.5 * (1 / k + 1 / kp), 1 / k + 0.5 / kp,
            0.5 * (k + kp), 0.5 * (2 * k + kp),
            k * (k + 2 * kp) / (k + kp))

# --------------------------------------------------------------------------- #
#  Exact 4-fold theta sum for the q marginal                                   #
# --------------------------------------------------------------------------- #
def Pq_exact(t, Delta, Dp=None, dmax=None, emax=None, tol=1e-18, normalise=False):
    """P_q(t) as the exact lattice sum; dmax/emax truncate the coherence sums."""
    Dp = Delta if Dp is None else Dp
    c, k = 1 / np.cosh(Delta ** 2), np.tanh(Delta ** 2)
    cp, kp = 1 / np.cosh(Dp ** 2), np.tanh(Dp ** 2)
    L = np.log(1 / tol)
    dM = int(np.ceil(np.sqrt(4 * k * L / np.pi))) + 1 if dmax is None else dmax
    eM = int(np.ceil(np.sqrt(kp * L / np.pi))) + 1 if emax is None else emax
    NM = int(np.ceil(np.sqrt(4 * L / (np.pi * k)))) + 2
    SM = int(np.ceil(np.sqrt(L / (np.pi * kp)))) + 2
    gv, gu = gkp(Delta, "v"), gkp(Dp, "u")
    pref = (np.sqrt(np.pi * k * kp / (k + kp))
            / (gv.inner(gv).real * gu.inner(gu).real))
    t = np.atleast_1d(np.asarray(t, dtype=float))
    out = np.zeros_like(t)
    for d in range(-dM, dM + 1):
        wd = np.exp(-np.pi * d * d / (4 * k))
        if wd < tol:
            continue
        N = np.arange(-NM, NM + 1)
        N = N[N % 2 == d % 2]
        for e in range(-eM, eM + 1):
            we = np.exp(-np.pi * e * e / kp)
            if wd * we < tol:
                continue
            S = np.arange(-SM, SM + 1)
            S = S[S % 2 == e % 2]
            W = np.exp(-np.pi * k * N ** 2 / 4)[:, None] * np.exp(-np.pi * kp * S ** 2)[None, :]
            mu = -0.5 * SQPI * (c * N[:, None] - 2 * cp * S[None, :])
            out += wd * we * np.einsum(
                "ij,ijt->t", W,
                np.exp(-(t[None, None, :] - mu[:, :, None]) ** 2 / (k + kp)))
    out *= pref
    if normalise:
        out = out / np.trapezoid(out, t)
    return out

# --------------------------------------------------------------------------- #
#  Stabilizer subsystem decomposition                                          #
# --------------------------------------------------------------------------- #
def rho_L(psi, Kmax=None, bmax=None, tol=1e-16):
    """Unnormalised 2x2 logical density matrix (trace = <psi|psi>)."""
    if bmax is None:
        bmax = int(np.ceil(np.abs(psi.mu.real).max() / SQPI
                           + 9 * np.sqrt(psi.s2) / SQPI)) + 2
    if Kmax is None:
        Kmax = max(9, int(np.ceil(9 * np.sqrt(psi.s2) / SQPI)) + 7)
    b = np.arange(-bmax, bmax + 1)
    lo, hi = (b - 0.5) * SQPI, (b + 0.5) * SQPI
    r = np.zeros((2, 2), complex)
    for K in range(-Kmax, Kmax + 1):
        if K == 0:
            w = 1.0
        elif K % 2 == 0:
            continue
        else:
            w = 2 * np.sin(np.pi * K / 2) / (np.pi * K)
        C = psi.mul(psi.shift(K * SQPI).conj(), tol).bin_integral(lo, hi)
        for j in (0, 1):
            r[j, (j + K) % 2] += w * C[b % 2 == j].sum()
    return r


def rho_L_direct(psi, n=240, bmax=50):
    """Reference: brute-force 2-D quadrature of int_P d^2v <j,v|psi><psi|j',v>."""
    v = (np.arange(n) + 0.5) / n * SQPI - SQPI / 2
    h = SQPI / n
    A = np.empty((2, n, n), complex)
    s = np.arange(-bmax, bmax + 1)
    for j in (0, 1):
        for i, vq in enumerate(v):
            qs = (2 * s + j) * SQPI + vq
            f = psi(qs)
            A[j, i, :] = np.pi ** -0.25 * (np.exp(-1j * v[None, :] * qs[:, None])
                                           * f[:, None]).sum(0)
    return np.array([[np.sum(A[j] * np.conj(A[k])) * h * h for k in (0, 1)]
                     for j in (0, 1)])


def stabilizer_density(psi, n=120, bmax=50):
    """Probability density of the stabilizer subsystem over the cell P."""
    v = (np.arange(n) + 0.5) / n * SQPI - SQPI / 2
    s = np.arange(-bmax, bmax + 1)
    W = np.zeros((n, n))
    for j in (0, 1):
        for i, vq in enumerate(v):
            qs = (2 * s + j) * SQPI + vq
            f = psi(qs)
            a = np.pi ** -0.25 * (np.exp(-1j * v[None, :] * qs[:, None]) * f[:, None]).sum(0)
            W[i, :] += np.abs(a) ** 2
    return v, W


_SX = np.array([[0, 1], [1, 0]], complex)
_SZ = np.array([[1, 0], [0, -1]], complex)


def pauli_frame(rho, tq, tp, Delta):
    """Undo the Pauli frame Xbar^j Zbar^k set by the nearest syndrome bins."""
    a = SQPI / np.cosh(Delta ** 2)
    j = int(np.round(tq / a)) % 2
    k = int(np.round(tp / a)) % 2
    U = np.linalg.matrix_power(_SX, j) @ np.linalg.matrix_power(_SZ, k)
    return U.conj().T @ rho @ U

# --------------------------------------------------------------------------- #
#  Fidelity and Effective Squeezing                                          #
# --------------------------------------------------------------------------- #

def maxFidToH(vec):
    # idea is we can just add up the two maximum elements of the list |u|, |v|, |w\, then multiply by 1/sqrt(2).
    # This is equivalent to calculating the sum of |u|+|v|+|w| and then taking away the minimum of |u|,|v|,|w|

    abs_vec=np.abs(vec)
    #print(vec)
    return ((np.sum(np.abs(vec))-np.min(abs_vec))/np.sqrt(2) + 1)/2

def bloch_vector(rho00,rho01,rho11):
    
    norm = rho00 + rho11
    rx = 2 * np.real(rho01) / norm
    ry = -2 * np.imag(rho01) / norm
    rz = 2 * rho00 / norm - 1
    return np.array([rx, ry, rz])


def _effective_squeezing(tr):
    """Delta_eff = sqrt(-ln|tr|^2 / (2 pi)).

    |tr|^2 is clipped to <= 1 only to protect against rounding (|tr| <= 1 holds
    exactly for a normalised state).
    """
    return float(np.sqrt(-np.log(min(np.abs(tr) ** 2, 1.0)) / (2 * np.pi)))


def effective_squeezing_p(psi):
    r"""Effective squeezing in p of the wavefunction `psi` (a GSum, any norm).

    Same procedure as All_GKP.py: normalise psi, take its overlap with itself
    displaced by 2 sqrt(pi) in position (the stabilizer Xbar^2),

        Tr_p = int psi(q) conj(psi(q + 2 sqrt(pi))) dq ,

    and return  Delta_p = sqrt(-ln|Tr_p|^2 / (2 pi)).
    Exact (no grid, no window): the integral is done analytically on the GSum.
    """
    psi = normalised(psi)
    tr = psi.inner(psi.shift(2 * SQPI))      # conj of Tr_p; same modulus
    return _effective_squeezing(tr)


def effective_squeezing_q(psi):
    r"""Effective squeezing in q of the wavefunction `psi` (a GSum, any norm).

    Same procedure as All_GKP.py: normalise psi and take the expectation of the
    stabilizer Zbar^2,

        Tr_q = int exp(2 i sqrt(pi) q) |psi(q)|^2 dq ,

    and return  Delta_q = sqrt(-ln|Tr_q|^2 / (2 pi)).
    Exact (no grid, no window): the integral is done analytically on the GSum.
    """
    psi = normalised(psi)
    tr = psi.inner(psi.phase(2 * SQPI))      # <psi| e^{2 i sqrt(pi) q} |psi>
    return _effective_squeezing(tr)

# --------------------------------------------------------------------------- #
#  Output calculations                                          #
# --------------------------------------------------------------------------- #

D = float(sys.argv[1])
slng = int(sys.argv[2])

Shifts_Q = [28,14,10,8,6,6,4,4,4,4]
Shifts_P = [34,18,12,10,8,6,6,6,4,4]

shift_q = Shifts_Q[int(D) - 1]
shift_p = Shifts_P[int(D) - 1]
        
Delta = D/10.0
e = EC(Delta, Delta)Delta = D/10.0
e = EC(Delta, Delta)

tq_vals = np.linspace(0, SQPI*shift_q, 100*shift_q)
tp_vals = np.linspace(0, SQPI*shift_p, 100*shift_p)

tp_vals_slc = tp_vals[2 * int(shift_p) * (slng - 1) : 2 * int(shift_p) * slng] #slice

fids = []
Deltas_p = []
Deltas_q = []

for tp in tp_vals_slc:
    for tq in tq_vals:
        
        psi_wrt = e.psi(tq, tp)
        rho_out = rho_L(psi_wrt)

        bloch_vec = bloch_vector(rho_out[0][0],rho_out[0][1],rho_out[1][1])
        fid_val = maxFidToH(bloch_vec)
        fids.append(fid_val)

        delta_p = effective_squeezing_p(psi_wrt)
        Deltas_p.append(delta_p)
        delta_q = effective_squeezing_q(psi_wrt)
        Deltas_q.append(delta_q)

for i in fids:
    print(i)

print('Squeezing in p')

for i in Deltas_p:
    print(i)

print('Squeezing in q')

for i in Deltas_q:
    print(i)