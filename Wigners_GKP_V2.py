import numpy as np
import matplotlib.pyplot as plt
import mpltex
import matplotlib.colors as mcolors
import os

# np.trapz was renamed to np.trapezoid in NumPy 2.0; work on either version.
try:
    trapezoid = np.trapezoid
except AttributeError:
    trapezoid = np.trapz

SQPI = np.sqrt(np.pi)

# Grid layout of the merged data files (same as in Fid_map.py / Prob_map.py):
# tq_vals = linspace(0, shift_q*sqrt(pi), 100*shift_q)
# tp_vals = linspace(0, shift_p*sqrt(pi), 100*shift_p)
DATA_RESOL = 100
Shifts_Q = [28, 14, 10, 8, 6, 6, 4, 4, 4, 4]
Shifts_P = [34, 18, 12, 10, 8, 6, 6, 6, 4, 4]

# Available data, as (file code, Delta, D used to pick the Shifts):
#   D = 2..10   -> file code D,  Delta = D/10   = 0.2, 0.3, ..., 1.0
#   22, 23, 24  -> file code n,  Delta = n/100  = 0.22, 0.23, 0.24
#                  (same Shifts as D = 2)
POINTS = [(D, D / 10, D) for D in range(2, 11)]
POINTS += [(code, code / 100, 2) for code in (22, 23, 24)]

FID_FILE = "Data_Fids_{}.txt"    # fidelities, 'Squeezing in p', p, 'Squeezing in q', q

P_HEADER = "Squeezing in p"
Q_HEADER = "Squeezing in q"


# --------------------------------------------------------------------------- #
#  Exact state of the GKP error-correction round (copied from Fid_map.py,     #
#  which cannot be imported because it runs its calculation on import)        #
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


class EC:
    """Steane-type GKP EC: ancilla squeezing `Delta`, data squeezing `Dp`."""

    def __init__(self, Delta, Dp=None, tol=1e-16):
        self.D = Delta
        self.Dp = Delta if Dp is None else Dp
        self.tol = tol
        self.kap = np.tanh(Delta ** 2)
        self.u = normalised(gkp(Delta, "u"))        # ancilla position wf
        self.v = normalised(gkp(Delta, "v"))        # ancilla momentum wf
        self.up = normalised(gkp(self.Dp, "u"))     # data position wf

    def psi(self, tq, tp):
        """Exact GSum for |psi(t_q,t_p)> (unnormalised)."""
        chi = self.v.mul(self.up.shift(tq), self.tol)
        if tp != 0.0:
            chi = chi.phase(-tp)
        return self.u.conv(chi, self.tol).scale(1 / np.sqrt(2 * np.pi))


# --------------------------------------------------------------------------- #
#  Wigner function                                                            #
# --------------------------------------------------------------------------- #
def Wigner(tq, tp, delta, P_vals, Q_vals):
    """
    Computes the Wigner distribution of the GKP error-correction output
    state |psi(tq, tp)> for ancilla and data squeezing `delta`.
    """
    if (delta > 0.3):
        M = 2000
    elif (delta > 0.2):
        M = 1000
    elif (delta > 0.15):
        M = 800
    else:
        M = 300 

    dx = SQPI/(2*M+1)

    # Exact wavefunction as a sum of Gaussians
    g = EC(delta, delta).psi(tq, tp)

    # Grid symmetric about zero that covers every Gaussian that matters
    # (terms below 1e-14 of the largest peak are ignored), plus 9 widths.
    relevant = g.peak() > 1e-14 * g.peak().max()
    sigma = np.sqrt(g.s2)
    L = np.abs(g.mu.real[relevant]).max() + 9 * sigma
    L = max(L, np.abs(np.max(Q_vals)) + 9 * sigma)
    xs = np.arange(-L, L + dx, dx)

    # Evaluate the wavefunction on the grid in chunks (terms x points array)
    wf = np.empty(len(xs), dtype=np.complex128)
    chunk = max(1, 4_000_000 // len(g))
    for s in range(0, len(xs), chunk):
        wf[s:s + chunk] = g(xs[s:s + chunk])
         
    Norma = np.complex128(trapezoid((np.abs(wf))**2, xs))
    wf = wf/np.sqrt(Norma)
         
    WigF = np.zeros((len(P_vals), len(Q_vals)), dtype=np.complex128)
         
    for idxP, P in enumerate(P_vals):
        exp_fac_tot = np.exp(2j * P * xs)
        for idxQ, Q in enumerate(Q_vals):
            x_min = max(-xs[-1], 2*Q - xs[-1])
            x_max = min(xs[-1], 2*Q + xs[-1])
            mask = (xs >= x_min) & (xs <= x_max)
            psi_x = wf[mask]
            psi_conj = psi_x[::-1]
            exp_fac = exp_fac_tot[mask]
            integrand = psi_x * np.conj(psi_conj) * exp_fac
            
            WigF[idxP, idxQ] = trapezoid(integrand, xs[mask]) * np.exp(-2j*Q*P)
            
    WigF /= np.pi
    return WigF


def read_squeezing_section(file_path, section, n_rows, n_cols):
    """
    Read only the 'p' or 'q' squeezing section of a merged Data_Fids_<code>.txt
    file (fidelities, 'Squeezing in p', p values, 'Squeezing in q', q values).
    Returns an array of shape (n_rows, n_cols): rows = tp index, cols = tq index.
    """
    with open(file_path, "r") as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    try:
        idx_p = lines.index(P_HEADER)
        idx_q = lines.index(Q_HEADER)
    except ValueError:
        raise ValueError(f"{file_path}: missing '{P_HEADER}' or '{Q_HEADER}' header")

    if section == 'p':
        block = lines[idx_p + 1: idx_q]
    else:
        block = lines[idx_q + 1:]

    expected = n_rows * n_cols
    if len(block) != expected:
        raise ValueError(f"{file_path}: section '{section}' has {len(block)} values, expected {expected}")

    return np.array(block, dtype=np.float64).reshape(n_rows, n_cols)


def find_point(delta):
    """Return (file code, Shifts index D) for a Delta value that has data."""
    for code, d, shift_id in POINTS:
        if np.isclose(d, delta):
            return code, shift_id
    available = ", ".join(str(d) for _, d, _ in sorted(POINTS, key=lambda p: p[1]))
    raise ValueError(f"No data for Delta={delta}. Available: {available}")


def load_wigner_data(delta, qdrt, data_limit, data_dir="", cache_dir="Wigner_Cache", wigner_resol=100):
    """
    Reads data, finds (tq, tp), and computes Wigner function grid for ANY data_limit.
    """
    if qdrt not in ('q', 'p'):
        raise ValueError("qdrt must be 'q' or 'p'")

    code, shift_id = find_point(delta)

    # 1. Setup caching - include limit in filename to distinguish different ranges.
    # The "_GKP" tag keeps these files separate from the vacuum-data caches.
    os.makedirs(cache_dir, exist_ok=True)
    limit_str = f"{data_limit:.2f}"
    cache_file = os.path.join(cache_dir, f"wigner_GKP_D{delta}_max{qdrt}_lim{limit_str}_res{wigner_resol}.npy")
    
    if os.path.exists(cache_file):
        print(f"Loading cached Wigner data for Delta={delta}, limit {data_limit}...")
        return np.load(cache_file)
        
    print(f"Calculating Wigner data for Delta={delta}, limit {data_limit}...")

    # 2. Reconstruct (tq, tp) coordinates from the merged data file
    file_path = os.path.join(data_dir, FID_FILE.format(code))
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Cannot find {file_path}. Ensure data_dir is correct.")

    shift_q = Shifts_Q[shift_id - 1]
    shift_p = Shifts_P[shift_id - 1]
    n_cols = DATA_RESOL * shift_q   # tq direction
    n_rows = DATA_RESOL * shift_p   # tp direction

    # Only the section that is needed (p or q) is read
    D_rows = read_squeezing_section(file_path, qdrt, n_rows, n_cols)

    def full_grid(rows):
        # Mirroring logic preserved from original
        left = rows[:, :-1][:, ::-1]
        full_rows = np.hstack([left, rows])
        top = full_rows[:-1, :][::-1, :]
        return np.vstack([top, full_rows])

    D_tot = full_grid(D_rows)

    i_D, j_D = np.unravel_index(D_tot.argmax(), D_tot.shape)
    i_D_min, j_D_min = np.unravel_index(D_tot.argmin(), D_tot.shape)
    
    # Coordinates where the data was computed: the quadrant grids are
    # linspace(0, shift*sqrt(pi), 100*shift) and are mirrored to negative values.
    tq_quad = np.linspace(0, shift_q * SQPI, n_cols)
    tp_quad = np.linspace(0, shift_p * SQPI, n_rows)
    tq_coords = np.concatenate([-tq_quad[:0:-1], tq_quad])
    tp_coords = np.concatenate([-tp_quad[:0:-1], tp_quad])
    
    if ((delta == 2.0) or (delta <= 0.2)):
        tq_max, tp_max = 0.0, 0.0
    elif ((delta > 0.2) and (delta <= 0.26)):
        tq_max, tp_max = tq_coords[j_D_min], tp_coords[i_D_min]
        print(D_tot[i_D_min, j_D_min])
    else:
        tq_max, tp_max = tq_coords[j_D], tp_coords[i_D]
    
    print(tq_max, tp_max)

    # 3. Calculate the Wigner grid using the user-defined limits
    p_vals = np.linspace(-data_limit, data_limit, wigner_resol)
    q_vals = np.linspace(-data_limit, data_limit, wigner_resol)
    
    Wigner_function = Wigner(tq_max, tp_max, delta, p_vals, q_vals)
    
    np.save(cache_file, Wigner_function)
    return Wigner_function

@mpltex.acs_decorator
def plot_wigner_grid():
    # --- CONFIGURATION ---
    # Change plot_limit to any value, e.g., 2.5, 4.0, or np.sqrt(np.pi)
    plot_limit = 8
    # One panel per entry: (Delta, quadrature of the maximum squeezing, 'q' or 'p')
    # Available Deltas: 0.2, 0.22, 0.23, 0.24, 0.3, 0.4, ..., 1.0
    configs = [(0.2, 'q'), (0.24, 'q'),(0.8, 'p'), (1.0, 'q')]
    # True: each pair of panels has its own colour scale (maximum taken over
    # that pair) and its own colour bar. False: one common scale for all
    # panels, with the colour bars all showing the same range.
    PER_ROW_SCALE = True
    # ---------------------
    
    resol = 100
    q_vals = np.linspace(-plot_limit, plot_limit, resol)
    p_vals = np.linspace(-plot_limit, plot_limit, resol)
    Q, P = np.meshgrid(q_vals, p_vals)
    
    # Labels are built from configs, so they always match the panels
    #labels = [rf"$\Delta = {delta}$, at $\mathbf{{t}}$ of $\Delta_{qdrt}^{{max}}$ " for delta, qdrt in configs]
    labels = []
    for delta, qdrt in configs:
            if (delta == 2.0):
                labels.append(rf"$\Delta \rightarrow \infty$, at $\mathbf t = \mathbf 0$ ")
            elif (delta <= 0.2):
                labels.append(rf"$\Delta = {delta}$, at $\mathbf t = \mathbf 0$ ")
            elif ((delta > 0.2) and (delta <= 0.26)):
                labels.append(rf"$\Delta = {delta}$, at $\mathbf{{t}}$ of $\Delta_{qdrt}^{{min}}$ ")
            else:
                labels.append(rf"$\Delta = {delta}$, at $\mathbf{{t}}$ of $\Delta_{qdrt}^{{max}}$ ")

    all_plot_data = []
    for delta, qdrt in configs:
        # Pass plot_limit here so load_wigner_data generates the correct grid
        Wigner_function = load_wigner_data(delta, qdrt, data_limit=plot_limit, wigner_resol=resol)
        all_plot_data.append(np.real(Wigner_function))
        
    global_vmax = max([np.max(data) for data in all_plot_data])
    v_min_eff = -0.04
    
    # Two panels per row; as many rows as needed
    n_panels = len(configs)
    ncols = 2
    nrows = int(np.ceil(n_panels / ncols))

    # 3-inch width; every row needs room for its own horizontal colour bar
    # (about 3.6 in for two rows).
    fig, axes = plt.subplots(nrows, ncols, figsize=(3, 1.75 * nrows + 0.1),
                             sharey=True, constrained_layout=True,
                             squeeze=False)
    axes_flat = axes.flatten()

    # Hide unused panels (odd number of configs)
    for ax in axes_flat[n_panels:]:
        ax.set_visible(False)
    
    counter = 0
    # One colour scale and one colour bar per row (horizontal pair of panels)
    for row in range(nrows):
        idxs = [row * ncols + c for c in range(ncols) if row * ncols + c < n_panels]
        
        
        if (counter == 0):
            v_min_eff = -0.1
        else:
            v_min_eff = -0.04

        vmax = max(np.max(all_plot_data[i]) for i in idxs) if PER_ROW_SCALE else global_vmax
        norm = mcolors.TwoSlopeNorm(vmin=v_min_eff, vcenter=0.0, vmax=vmax)
        # Explicitly define the levels from -0.04 to the maximum.
        levels = np.linspace(v_min_eff, vmax, 200)
        
        
        for i in idxs:
            ax = axes_flat[i]
            col = i % ncols

            ax.set_rasterization_zorder(0)
            im = ax.contourf(Q, P, all_plot_data[i], levels=levels, cmap='RdBu_r',
                             norm=norm, extend='min', zorder=-2)

            # Text box: white semi-transparent background, rounded padding, small font
            ax.text(0.05, 0.95, labels[i], transform=ax.transAxes,
                    fontsize=7, fontweight='normal', va='top', ha='left',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='#ffffff', alpha=0.85, edgecolor='none'))

            ax.set_xlim(-plot_limit, plot_limit)
            ax.set_ylim(-plot_limit, plot_limit)

            # Make every panel a perfect square (the q and p ranges are equal, so
            # this also gives equal scaling on both axes)
            ax.set_box_aspect(1)

            # Match reference image tick style: inward pointing, on all sides
            ax.tick_params(direction='in', top=True, right=True, labelsize=7)

            # q label under every panel (each row has its own colour bar below),
            # p label on the left column
            ax.set_xlabel(r'$q$', fontsize=8)
            if col == 0: ax.set_ylabel(r'$p$', fontsize=8)

        # Colour bar for this row, spanning its panels
        if (counter == 0):
            cbar_ticks = np.arange(-0.1, vmax + 0.05, 0.1)
            cbar = fig.colorbar(im, ax=[axes_flat[i] for i in idxs], orientation='horizontal',
                                aspect=40, pad=0.05, ticks=cbar_ticks, shrink=1.0)
            cbar.ax.tick_params(labelsize=7)
            #cbar.set_label('Wigner Function $W(q, p)$', size=8)
        else:
            cbar_ticks = np.arange(-0.04, vmax + 0.04, 0.04)
            cbar = fig.colorbar(im, ax=[axes_flat[i] for i in idxs], orientation='horizontal',
                                aspect=40, pad=0.05, ticks=cbar_ticks, shrink=1.0)
            cbar.ax.tick_params(labelsize=7)
            cbar.set_label('Wigner Function $W(q, p)$', size=8)
        
        counter += 1
    
    plt.savefig(f"Wigner_{nrows}x{ncols}_Grid_GKP_fix.pdf", bbox_inches='tight', dpi=300)
    #plt.show()

if __name__ == "__main__":
    plot_wigner_grid()
