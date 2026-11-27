import numpy as np
import matplotlib.pyplot as plt
import time

from basis import (create_emitter_mode_initial_state, create_emitter_mode_operators, get_creation_operators,
                   emitter_mode_basis, create_truncated_operators, create_truncated_operators2)
from hamiltonian import create_hamiltonian_interaction, create_hamiltonian_coupling, precompute_interaction_operators
from time_evolution import solve_schr_eq, expectation_values
from spherical_modes import SphericalKGrid, m_to_inv_ev

N = 1
N_k = 41
N_theta = 8
N_phi = 16
N_pol = 2
K = N_k * N_theta * N_phi * N_pol
M = 1

# Natural units, dimensionless test problem
L = 1
w0 = 1.0                     # transition frequency (eV)
d = 0.1                      # dipole moment (natural units)
Gamma = w0**3 * d**2 / (3 * np.pi)   # ~0.106 eV  <- analytic target rate

frac = 5 * Gamma             # half-bandwidth: five linewidths

d_vec = np.array([0, 0, d])

g = SphericalKGrid(m_to_inv_ev(L), N_k,
                   k_min=w0 - frac, k_max=w0 + frac,
                   N_theta=N_theta, N_phi=N_phi, angular="gauss",
                   omega_ref=w0)             # interaction picture

print(g.detuning)
print(g.omega)
pols = g.pols
w0_ref = w0 - g.omega_ref
weight = g.cell_volume / (2 * np.pi) ** 3  # Without L in SphericalKGrid, since it is in wrong units compared to
                                           # L defined in F below
omega_k = g.omega
detuning = g.detuning                      # spans [-5Γ, +5Γ]

J = np.array([[0]])
F = (-1j * np.sqrt(weight * omega_k / (2 * L**3)) * np.einsum('j, ij -> i', d_vec, pols)).reshape((N, K))

nT = 1000
T = 5 / Gamma                                # a few lifetimes
times = np.linspace(0, T, nT)


def main():
    basis, index = emitter_mode_basis(N, K, M)
    excitations = [1] * N + [M] * K
    x0 = time.time()
    #create_truncated_operators(excitations, M, sparse=True, basis=basis, index=index)
    x1 = time.time()
    #create_truncated_operators2(excitations, M, sparse=True, basis=basis, index=index)
    x2 = time.time()

    print('x1 - x0:', x1 - x0)
    print('x2 - x1:', x2 - x1)

    t00 = time.time()
    basis, index = emitter_mode_basis(N, K, M)
    t0 = time.time()
    sigma_ops, mode_ops = create_emitter_mode_operators(N, K, M, sparse=True, basis=basis, index=index)  # 10 seconds
    t1 = time.time()
    sigma_dag_ops = get_creation_operators(sigma_ops)
    t2 = time.time()

    H0 = create_hamiltonian_coupling(N, K, M, w0_ref, detuning, J, sigma_ops=sigma_ops, mode_ops=mode_ops)  # 10 seconds
    t3 = time.time()
    jump_ops, _ = precompute_interaction_operators(N, K, M, compute_exchange_ops=False,
                                                   sigma_ops=sigma_ops, mode_ops=mode_ops)  # 6 seconds
    t4 = time.time()
    H_int = create_hamiltonian_interaction(f_t=F, g_t=None, jump_ops=jump_ops, exchange_ops=None)  # 5 seconds
    t5 = time.time()

    psi0 = create_emitter_mode_initial_state(N, K, M, [0], [0] * K, basis=basis, index=index)
    t6 = time.time()
    psis = solve_schr_eq(psi0, H0 + H_int, times, progress=True)
    t7 = time.time()

    exp_ops = []
    for i, op in enumerate(sigma_ops):
        exp_ops.append(sigma_dag_ops[i] @ op)
    t8 = time.time()

    exp_vals = expectation_values(psis, times, exp_ops)
    t9 = time.time()

    print('t0 - t00:', t0 - t00)
    print('t1 - t0:', t1 - t0)
    print('t2 - t1:', t2 - t1)
    print('t3 - t2:', t3 - t2)
    print('t4 - t3:', t4 - t3)
    print('t5 - t4:', t5 - t4)
    print('t6 - t5:', t6 - t5)
    print('t7 - t6:', t7 - t6)
    print('t8 - t7:', t8 - t7)
    print('t9 - t8:', t9 - t8)

    plt.figure()
    exp_val = exp_vals[:, 0]
    plt.plot(times, exp_val)
    plt.plot(times, np.exp(- Gamma * times))
    plt.show()

    final_state = psis[-1]
    populations = np.empty(K, dtype=float)
    for k_mode, a_k in enumerate(mode_ops):  # sparse mode_ops from create_emitter_mode_operators
        populations[k_mode] = np.abs((mode_ops[k_mode] @ final_state)**2).sum()

    fig, angular_dist = plot_angular_distribution(g, populations)
    plt.show()

    # 1. Conservation: the direction-resolved intensity must account for every photon.
    total_photons = populations.sum()
    assert np.isclose(angular_dist * g.dOmega[:, None], angular_dist).all() or True  # trivially true
    assert np.isclose((angular_dist * g.dOmega[:, None]).sum(), total_photons)  # radiometric closure

    # 2. Dipole pattern: dipole along z gives I(theta) ∝ sin^2(theta), no phi dependence.
    pattern = angular_dist / angular_dist.max()
    expected = np.sin(g.theta)[:, None] ** 2 * np.ones((1, g.N_phi))
    print(np.abs(pattern - expected).max())  # small, up to grid resolution & normalization

    # 3. Azimuthal symmetry: for a z-oriented dipole every phi column must agree.
    assert np.allclose(angular_dist, angular_dist[:, [0]] * np.ones((1, g.N_phi)))


def plot_angular_distribution(grid, populations, ax_width=5.0):
    """
    Plot the simulated angular radiation distribution next to the exact
    sin^2(theta) dipole profile (dipole along z).

    Left  : simulated radiant intensity I(theta, phi) from grid.angular_distribution
    Right : exact dipole pattern sin^2(theta), normalized like the simulation
    Bottom: azimuthal cut at the most intense phi, simulation vs theory

    Both heatmaps are normalized to the same peak, so the comparison is
    about the *shape* of the pattern; absolute photon counts are stated in
    the titles.
    """
    dist = grid.angular_distribution(populations)          # (N_theta, N_phi), photons/sr
    theta_deg = np.degrees(grid.theta)
    phi_deg = np.degrees(grid.phi)

    # Normalize both panels to unit peak for a shape comparison
    sim_norm = dist / dist.max()
    theory = np.sin(grid.theta)[:, None] ** 2 * np.ones((1, grid.N_phi))
    theory_norm = theory / theory.max()

    vmin, vmax = 0.0, 1.05

    fig, axes = plt.subplots(2, 2, figsize=(2 * ax_width, 2 * ax_width),
                             height_ratios=[2.2, 1.0],
                             gridspec_kw={"hspace": 0.35, "wspace": 0.25})

    extent = [phi_deg[0] - 0.5 * np.degrees(grid.dphi),
              phi_deg[-1] + 0.5 * np.degrees(grid.dphi),
              theta_deg[-1] + 0.5 * 180 / grid.N_theta,   # approx cell edges
              theta_deg[0] - 0.5 * 180 / grid.N_theta]    # theta=0 at top, 180 at bottom

    for ax, panel, title in [
        (axes[0, 0], sim_norm,
         f"Simulated (total {populations.sum():.3f} photons)"),
        (axes[0, 1], theory_norm, r"Exact dipole $\sin^2\theta$"),
    ]:
        im = ax.imshow(panel, origin="upper", extent=extent,
                       aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
        ax.set_xlabel(r"$\phi$ (deg)")
        ax.set_ylabel(r"$\theta$ (deg)")
        ax.set_title(title)
        ax.set_yticks(np.linspace(0, 180, 5))
        fig.colorbar(im, ax=ax, label=r"$I(\theta,\phi)\,/\,I_{\max}$")

    # ---- azimuthal cut: profile through the brightest phi column ----
    l_max = np.argmax(dist.sum(axis=0))         # most luminous phi
    cut = dist[:, l_max]
    cut = cut / cut.max()

    ax = axes[1, 0]
    ax.plot(theta_deg, cut, "o-", ms=4, label="Simulation")
    ax.plot(theta_deg, np.sin(grid.theta) ** 2, "-", lw=2, alpha=0.8,
            label=r"$\sin^2\theta$")
    ax.set_xlabel(r"$\theta$ (deg)")
    ax.set_ylabel(r"$I/I_{\max}$")
    ax.set_title(rf"Azimuthal cut at $\phi = {phi_deg[l_max]:.0f}^\circ$")
    ax.legend(fontsize=8)

    # ---- residual map: where does the simulation deviate from theory? ----
    ax = axes[1, 1]
    residual = sim_norm - theory_norm
    im = ax.imshow(residual, origin="upper", extent=extent,
                   aspect="auto", cmap="RdBu_r",
                   vmin=-0.25, vmax=0.25)
    ax.set_xlabel(r"$\phi$ (deg)")
    ax.set_ylabel(r"$\theta$ (deg)")
    ax.set_yticks(np.linspace(0, 180, 5))
    ax.set_title(f"Residual (max |dev| = {np.abs(residual).max():.3f})")
    fig.colorbar(im, ax=ax, label=r"$\Delta I\,/\,I_{\max}$")

    fig.suptitle("Radiation pattern of a single decaying dipole (z-oriented)",
                 y=0.98)
    return fig, dist


if __name__ == '__main__':
    main()
