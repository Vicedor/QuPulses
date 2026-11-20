"""
spherical_modes.py

Spherical (k, theta, phi) mode grid for quantized free-space optics.

Discretizes the k-space continuum of a cubic quantization volume V = L^3
into a finite set of modes labelled by shell index n, polar index m,
azimuthal index l and polarization lambda.

Two distinct per-mode quantities are stored:

  cell_volume[nml] = k_n^2 * dk * dOmega_m        (k-space volume of the cell)
  weight[nml]      = cell_volume * (L/2pi)^3     (dimensionless: number of
                                                  cubic-box k-vectors the
                                                  cell represents)

With these, the two fundamental sums read

  integrate(f) :  sum over cells of  cell_volume * f   ~=  Int d^3k f(k)
                  (pure k-space quadrature; no L dependence)

  mode_sum(f)  :  sum over ALL modes (both polarizations) of
                  weight * f  ~=  sum over all cubic modes (a,b,c,lambda)
                  (physical mode sums: photon counts, thermal energy, ...
                   grows with L^3 as it must)

Operator normalization: rescaled operators a_i = sqrt(weight_i) * a_cont(i)
satisfy [a_i, a_j^dag] = delta_ij and represent properly normalized box
modes (one photon in cell i = coherent superposition of the w_i cubic
modes it groups).

Angular sampling:
  * 'gauss'   : Gauss-Legendre nodes in mu = cos(theta) (exact quadrature,
                recommended for overlaps/integrals).
  * 'uniform' : uniform nodes in mu; every angular cell then has exactly
                equal solid angle dOmega = dmu * dphi.

Radial sampling is midpoint (cell-centered shells), so k = 0 is never a node.
"""

import numpy as np

from typing import Optional

# ---- natural-unit conversion constants (CODATA values) --------------------
HBARC_EV_M = 1.973269804e-7          # hbar*c in eV*m
HBAR_EV_S = 6.582119569e-16          # hbar in eV*s
M_TO_INV_EV = 1.0 / HBARC_EV_M       # 1 meter in eV^-1  (= 5.0677307e6)
C_LIGHT_SI = 299_792_458.0           # only for SI-side helper computations


def m_to_inv_ev(length_m):
    """Convert a length in SI meters to natural units (eV^-1)."""
    return length_m * M_TO_INV_EV


def inv_m_to_ev(k_inv_m):
    """Convert a wavenumber in rad/m to energy units (eV), k[E] = hbar*c*k."""
    return k_inv_m * HBARC_EV_M


def wavelength_to_ev(wl_m):
    """Photon energy (eV) of a vacuum wavelength given in meters."""
    return inv_m_to_ev(2 * np.pi / wl_m)


def angfreq_to_ev(w_rad_s):
    """Convert an angular frequency [rad/s] to energy in natural units (eV): E = hbar*w."""
    return w_rad_s * HBAR_EV_S


class SphericalKGrid:
    """Finite mode grid for free-space quantized field in spherical
    k-coordinates. All quantities in natural units (hbar = c = 1):
    k in eV, L in eV^-1, omega = k."""

    def __init__(self, L: float, N_k: int, k_min: float, k_max: float, N_theta: int,
                 N_phi: Optional[int] = None, angular: str = "gauss", omega_ref: float = 0.0):
        """
        Parameters
        ----------
        L : float
            Side length of the (formal) quantization cube. Sets the mode
            density: each k-space cell of volume (2*pi/L)^3 is one cubic mode.
            Enters ONLY through `weight`, not through node positions.
        N_k : int
            Number of radial shells.
        k_min, k_max : float
            Radial extent of the grid (k_min > 0; the k = 0 mode is excluded
            physically). Choose k_min/k_max around your frequency band of interest.
        N_theta : int
            Number of polar nodes (in mu = cos(theta)).
        N_phi : int or None
            Number of azimuthal nodes per ring. Defaults to 2*N_theta
            (~square angular cells on the sphere).
        angular : {'gauss', 'uniform'}
            Polar sampling rule (see module docstring).
        omega_ref : float
            A reference frame for the interaction picture rotating frame
        """
        if angular not in ("gauss", "uniform"):
            raise ValueError("angular must be 'gauss' or 'uniform'")
        if k_min <= 0:
            raise ValueError("k_min must be positive (k = 0 is not a photon mode)")

        if N_phi is None:
            N_phi = 2 * N_theta

        self.L = float(L)
        self.angular = angular
        self.N_k, self.N_theta, self.N_phi = int(N_k), int(N_theta), int(N_phi)
        self.k_min, self.k_max = float(k_min), float(k_max)
        self.dk = (self.k_max - self.k_min) / self.N_k

        # ---- radial nodes (midpoint) --------------------------------------
        self.k = self.k_min + (np.arange(self.N_k) + 0.5) * self.dk          # (N_k,)

        # ---- angular nodes -------------------------------------------------
        self.dphi = 2 * np.pi / self.N_phi
        self.phi = (np.arange(self.N_phi) + 0.5) * self.dphi
        if angular == "gauss":
            mu, w_mu = np.polynomial.legendre.leggauss(self.N_theta)
            # Gauss-Legendre weights sum to 2 = Int_{-1}^{1} dmu; times the
            # uniform azimuthal slice 2*pi/N_phi this reproduces Int dOmega = 4*pi.
            self.dOmega = w_mu[:] * self.dphi           # (N_theta, 1)
        else:  # uniform in mu: equal solid angle per cell
            dmu = 2.0 / self.N_theta
            mu = -1.0 + (np.arange(self.N_theta) + 0.5) * dmu
            self.dOmega = np.full(self.N_theta, dmu * self.dphi)
        self.mu = mu                                   # mu = cos(theta), shape (N_theta)
        self.theta = np.arccos(np.clip(mu, -1.0, 1.0))  # clip strictly not necessary, since mu in [-1, 1]

        # ---- flatten the (n, m, l, lambda) lattice --------------------------
        n, m, l, lam = np.indices((self.N_k, self.N_theta, self.N_phi, 2))
        self.n = n.ravel()
        self.m = m.ravel()
        self.l = l.ravel()
        self.pol = lam.ravel()
        self.Nmodes = self.n.size                      # includes factor 2 for polarizations
        self.Ncells = self.N_k * self.N_theta * self.N_phi  # distinct k-cells

        # ---- mode data (flat arrays indexed by i) ---------------------------
        kn = self.k[self.n]
        tm = self.theta[self.m]
        pl = self.phi[self.l]
        st = np.sin(tm)
        ct = np.cos(tm)
        sp = np.sin(pl)
        cp = np.cos(pl)

        self.kvec = np.stack([kn * st * cp, kn * st * sp, kn * self.mu[self.m]], axis=1)  # (Nmodes, 3), eV
        self.omega = kn                              # c = 1: omega = k, in eV
        self.omega_ref = float(omega_ref)
        self.detuning = self.omega - self.omega_ref

        # geometric k-space volume of the cell: Jacobian * spacings
        self.cell_volume = kn**2 * self.dk * self.dOmega[self.m]       # (Nmodes,)
        # dimensionless mode-count weight: cubic k-vectors represented per cell
        self.weight = self.cell_volume * (self.L / (2 * np.pi)) ** 3      # (Nmodes,)

        # transverse polarization basis e_theta, e_phi for each direction
        e_theta = np.stack([ct * cp, ct * sp, -st], axis=1)
        e_phi = np.stack([-sp, cp, np.zeros_like(sp)], axis=1)
        self.pols = np.empty_like(self.kvec)
        self.pols[self.pol == 0] = e_theta[self.pol == 0]
        self.pols[self.pol == 1] = e_phi[self.pol == 1]
        #self.pols = np.stack([e_theta, e_phi], axis=1)                   # (Nmodes, 2, 3)

        # ---- self-checks on the quadrature ----------------------------------
        assert np.all(self.weight > 0), "non-positive quadrature weight"
        assert np.all(self.dOmega > 0), "non-positive solid-angle cell"
        total_solid_angle = self.dOmega[self.m][self.pol == 0].sum() / self.N_k
        assert abs(total_solid_angle - 4 * np.pi) < 1e-10 * 4 * np.pi, \
            f"angular quadrature does not cover 4*pi steradians, but {total_solid_angle/(4*np.pi):.2f}*4*pi steradians"
        # Check k-vectors and polarizations are orthogonal
        assert np.allclose(np.einsum('ij, ij -> i', self.kvec, e_theta), 0)
        assert np.allclose(np.einsum('ij, ij -> i', self.kvec, e_phi), 0)
        assert np.allclose(np.einsum('ij, ij -> i', e_theta, e_phi), 0)

    @classmethod
    def from_SI(cls, L_m, N_k, wl_min_m, wl_max_m, N_theta,
                N_phi=None, angular="gauss", omega_ref: float = 0.0):
        """Build the grid from SI inputs: box length L in meters and a
        wavelength band [wl_max_m, wl_min_m] in meters (order does not
        matter; the band is converted to k in eV via k = hbar*c*2pi/lambda).
        All internal quantities are natural units."""
        k_hi = inv_m_to_ev(2 * np.pi / min(wl_min_m, wl_max_m))
        k_lo = inv_m_to_ev(2 * np.pi / max(wl_min_m, wl_max_m))
        return cls(m_to_inv_ev(L_m), N_k, k_lo, k_hi, N_theta, N_phi=N_phi, angular=angular,
                   omega_ref=angfreq_to_ev(omega_ref))

    def angular_distribution(self, populations, per_solid_angle=True, energy_weighted=False):
        """
        Distribute a final-state mode population over polar directions.

        Each grid mode points in the direction (theta_m, phi_l) of its
        angular cell; this routine sums the photon population of every
        radial shell and both transverse polarizations belonging to each
        angular cell, giving the amount of radiation escaping in that
        direction. Since the populations of the rescaled modes
        a_i = sqrt(weight_i) * a_cont(i) already count physical photons
        (one photon in cell i = one photon spread over its weight_i cubic
        box modes), the populations enter with unit weight -- no extra
        weight factor must be applied.

        Parameters
        ----------
        populations : (Nmodes,) array_like
            Photon population of each flat mode index i, e.g. the
            expectation values <a_i^dag a_i> of the final state. Must be
            ordered exactly like the flat mode indexing of this grid
            (same ordering as kvec, omega, pols).
        per_solid_angle : bool, optional
            If True (default), divide each angular cell by its solid angle
            dOmega_m, returning a radiant intensity I(theta, phi) in
            photons per steradian, so that
                sum_ml I[m, l] * dOmega[m] == total photon number.
            If False, return the raw photon count accumulated per cell
            (cells then have unequal solid angles under 'gauss' sampling).
        energy_weighted : bool, optional
            If True, weight each mode's population by its frequency omega_i
            (= k_i), converting the photon distribution into an energy
            distribution. Useful when the populated band spans shells with
            very different photon energies.

        Returns
        -------
        dist : (N_theta, N_phi) ndarray
            dist[m, l] is the radiation escaping into the direction
            (theta[m], phi[l]). Rows follow self.theta, columns self.phi.

        Raises
        ------
        ValueError: If `populations` does not have one entry per grid mode.
        """
        pops = np.asarray(populations)
        if pops.shape != (self.Nmodes,):
            raise ValueError(
                f"populations must have {self.Nmodes} entries (one per flat "
                f"grid mode), got shape {pops.shape}")

        vals = pops
        if energy_weighted:
            vals = vals * self.omega

        # Flat layout is (n, m, l, lambda): sum over radial shells (axis 0)
        # and polarizations (axis 3), leaving one value per angular cell.
        dist = vals.reshape(self.N_k, self.N_theta, self.N_phi, 2).sum(axis=(0, 3))

        if per_solid_angle:
            dist = dist / self.dOmega[:, None]

        return dist

    def index(self, n: int, m: int, l: int, pol: int):
        """Flat index from (shell, polar, azimuthal, polarization) indices."""
        return ((n * self.N_theta + m) * self.N_phi + l) * 2 + pol

    def unpack(self, i: int):
        """Inverse of index(): (n, m, l, pol) from flat index."""
        pol = i % 2
        s = i // 2
        l = s % self.N_phi
        s //= self.N_phi
        m = s % self.N_theta
        n = s // self.N_theta
        return n, m, l, pol

    def integrate(self, f):
        """Quadrature of  Int d^3k f(k)  over the grid region.

        Sums each k-cell ONCE (lambda = 0 entries only) using the geometric
        cell volume. Result is L-independent and directly comparable to an
        analytic k-space integral.
        """
        one_pol = (self.pol == 0)
        return np.sum(self.cell_volume[one_pol] * np.asarray(f)[one_pol])

    def mode_sum(self, f):
        """Sum over ALL modes (both polarizations) of weight_i * f_i.

        Approximates the sum over all cubic modes (a, b, c, lambda):
        for polarization-independent f this equals
        2 * (L/2pi)^3 * Int d^3k f(k).  Use for physical observables that
        count both polarizations (photon numbers, thermal energy, ...).
        """
        return np.sum(self.weight * np.asarray(f))

    def mode_count_exact(self):
        """Exact number of cubic k-vectors in the sampled k-region (no pol. factor)."""
        vol = 4 * np.pi / 3 * (self.k_max**3 - self.k_min**3)
        return (self.L / (2 * np.pi)) ** 3 * vol

    def dos_check(self):
        """Compare summed weights to the exact cubic k-vector count."""
        return {"sum_weights_one_pol": self.weight[self.pol == 0].sum(),
                "sum_weights_both_pol": self.weight.sum(),  # = 2x exact count
                "exact_cubic_count": self.mode_count_exact()}

    def density_of_states(self):
        """Number of cubic k-vectors per radial shell (one polarization;
        multiply by 2 to include both polarizations)."""
        w = self.weight[self.pol == 0].reshape(self.N_k, self.N_theta, self.N_phi)
        return w.sum(axis=(1, 2))

    def __repr__(self):
        return (f"SphericalKGrid(Nmodes={self.Nmodes}, N_k={self.N_k}, "
                f"N_theta={self.N_theta}, N_phi={self.N_phi}, "
                f"k=[{self.k_min:.4g},{self.k_max:.4g}] eV, omega=k, "
                f"angular='{self.angular}')")


if __name__ == "__main__":
    # Example: 1500-1600 nm band, L = 1 m formal box.
    # SI construction (converted internally to natural units):
    g = SphericalKGrid.from_SI(L_m=1.0, N_k=50, wl_min_m=1.50e-6,
                               wl_max_m=1.60e-6, N_theta=32, angular="gauss")
    print(g)
    print(f"band in natural units : k in [{g.k_min:.6f}, {g.k_max:.6f}] eV")
    print(f"box length            : L = {g.L:.6e} eV^-1  (= 1 m)")
    print(f"omega = k             : omega in [{g.omega.min():.6f}, "
          f"{g.omega.max():.6f}] eV")

    # Quadrature check:  Int d^3k k^2  over the band, ONE polarization.
    # Exact value: 4*pi * Int k^4 dk = (4*pi/5) * (k_max^5 - k_min^5).
    f_vals = (g.k[g.n])**2                       # f(k) = k^2 evaluated per mode
    numeric = g.integrate(f_vals)
    exact = 4 * np.pi / 5 * (g.k_max**5 - g.k_min**5)
    print(f"Int d^3k k^2 (numeric)   : {numeric:.10e}")
    print(f"Int d^3k k^2 (exact)     : {exact:.10e}")
    print(f"relative error           : {abs(numeric/exact - 1):.3e}")

    # ---- check 2: mode counting (convention B) -----------------------------
    chk = g.dos_check()
    print(f"sum weights (one pol)  : {chk['sum_weights_one_pol']:.6e}")
    print(f"sum weights (both pol) : {chk['sum_weights_both_pol']:.6e}")
    print(f"exact cubic count      : {chk['exact_cubic_count']:.6e}")
    ones = np.ones(g.Nmodes)
    print(f"mode_sum(1)/exact count: {g.mode_sum(ones)/chk['exact_cubic_count']:.6f}"
          "   (expect 2.0)")

    # ---- check 3: consistency between the two conventions -----------------
    # integrate(f) * (L/2pi)^3 * 2  must equal  mode_sum(f) exactly.
    lhs = g.integrate(f_vals) * (g.L / (2 * np.pi))**3 * 2
    print(f"conventions consistent : {np.isclose(lhs, g.mode_sum(f_vals))}")

    # ---- check 4: SI/natural cross-validation ------------------------------
    # The same grid built directly in natural units must match bit-for-bit.
    g_direct = SphericalKGrid(m_to_inv_ev(1.0), 50, g.k_min, g.k_max,
                              32, angular="gauss")
    print(f"SI/natural consistency : "
          f"{np.allclose(g.kvec, g_direct.kvec) and np.allclose(g.weight, g_direct.weight)}")

    # ---- check 5: indexing round-trip -------------------------------------
    i = g.index(7, 3, 11, 1)
    assert g.unpack(i) == (7, 3, 11, 1)
    print("index round-trip OK, e.g. mode", i, "-> k-vector (eV) =", g.kvec[i],
          "omega (eV) =", g.omega[i])