import numpy as np
import qutip as qt
import matplotlib.pyplot as plt
from cmath import phase
import pickle
from scipy.interpolate import CubicSpline
from scipy.fft import ifft, fftfreq, fftshift

from util.physics_functions import run_autocorrelation
import util.physics_functions as ph
import util.math_functions as m
from util.quantumsystem import QuantumSystem
from SLH import network as nw
from SLH import component_factory as cf
from util import pulse as p
from util.plots import LineOptions

from typing import List, Any

from log_neg_map import (DrivenAtom, DrivenAtomWithOutput, convert_enr_to_dense, logarithmic_negativity,
                         eigval_brent_file, takagi_brent_file)
from analytical_solution import AnalyticalSolution


def main():
    analyze_optimal_state_eigval()


def analyze_optimal_state_eigval():
    with open(eigval_brent_file, 'rb') as file:
        dic = pickle.load(file)

    hs = sorted(dic)

    full_max_log_negativity = []
    for h in hs:
        sub_dic = dic[h]
        max_log_negativity = sub_dic['max_log_negativity']
        full_max_log_negativity.append(max_log_negativity)

    full_max_log_negativity = np.array(full_max_log_negativity)
    max_i, max_j = np.unravel_index(np.argmax(full_max_log_negativity), shape=full_max_log_negativity.shape)
    max_log_neg = np.max(full_max_log_negativity)

    max_h = hs[max_i]
    OmegaRs = dic[max_h]['OmegaRs']
    Ts = dic[max_h]['Ts']
    max_OmegaR = OmegaRs[max_j]
    max_T = Ts[max_j]

    print(max_h, max_OmegaR, max_T, max_log_neg)

    Omega = 2 * max_OmegaR * max_h / (1 + max_h ** 2)
    Delta = max_OmegaR * (1 - max_h ** 2) / (1 + max_h ** 2)
    T = max_T
    nT = 1000
    times = np.linspace(0, T, nT)

    Ns = [2, 11, 11]
    excitations = 12

    driven_atom = DrivenAtom(times, Omega, Delta)

    # Perform the correlation function calculation and its decomposition to find the output modes
    vals_list, vecs_list = run_autocorrelation(driven_atom, n=7, trim=False, plot=False)

    # Unpack the vals and vecs for the first dissipation operators
    vals, vecs = vals_list[0], vecs_list[0]

    """
    # Create an array to store the logarithmic negativity
    logarithmic_negativities = np.zeros((len(vecs), len(vecs)))

    # Loop over pairs of output modes
    for n, vec1 in enumerate(vecs):
        for m, vec2 in enumerate(vecs):
            # Only compute the lower triangle of the symmetrix matrix
            if n <= m:
                continue

            # Create an atom with the two output modes and the chosen parameters and Hilbert space
            driven_atom_with_output = DrivenAtomWithOutput([vec1, vec2], times, Omega, Delta, Ns, excitations)

            # Evolve the master equation and find the final quantum state
            result: qt.solver.Result = ph.run_quantum_system(driven_atom_with_output, plot=False, verbose='')
            final_state = result.final_state

            # Convert the quantum state from energy restricted dimensions to dense Hilbert space dimensions
            rho_full = convert_enr_to_dense(final_state, Ns, excitations)

            # Compute the logarithmic negativity of the two output modes
            logarithmic_negativities[n, m] = logarithmic_negativity(qt.ptrace(rho_full, [1, 2]))

    i, j = np.unravel_index(np.argmax(logarithmic_negativities), logarithmic_negativities.shape)
    log_neg_ij = logarithmic_negativities[i, j]
    assert np.isclose(max_log_neg, log_neg_ij)
    """
    i = 1
    j = 0

    vec_i = vecs[i]
    vec_j = vecs[j]

    plt.figure()
    plt.plot(times, vec_i, label=f'mode {i}')
    plt.plot(times, vec_j, label=f'mode {j}')
    plt.legend()
    plt.show()

    long_times = np.array([times[i] if i < len(times) else 0 for i in range(20*len(times))])

    # Perform the fast fourier transform to find the frequency domain representation using the length n of the long
    # times. The ifft procedure appends 0's to the pulses based on this n
    n = len(long_times)
    dt = long_times[1] - long_times[0]
    v_i_w = fftshift(ifft(vec_i, n=n, norm='ortho'))
    v_j_w = fftshift(ifft(vec_j, n=n, norm='ortho'))
    freq = fftshift(2*np.pi * fftfreq(n, d=dt))

    #freq, v_i_w = m.fast_fourier_transform(times, vec_i)
    #freq, v_j_w = m.fast_fourier_transform(times, vec_j)

    plt.figure()
    plt.plot(freq, v_i_w * np.conjugate(v_i_w), label=r'$v_1(\omega)$')
    plt.plot(freq, v_j_w * np.conjugate(v_j_w), label=r'$v_2(\omega)$')
    plt.plot([-Omega, -Omega], [0, np.max(v_j_w * np.conjugate(v_j_w))])
    plt.plot([Omega, Omega], [0, np.max(v_j_w * np.conjugate(v_j_w))])
    plt.xlim([-5, 5])
    plt.legend()
    plt.show()

    driven_atom_with_output = DrivenAtomWithOutput([vec_i, vec_j], times, Omega, Delta, Ns, excitations)

    # Evolve the master equation and find the final quantum state
    result: qt.solver.Result = ph.run_quantum_system(driven_atom_with_output, plot=False, verbose='')
    final_state = result.final_state

    # Convert the quantum state from energy restricted dimensions to dense Hilbert space dimensions
    rho_full = convert_enr_to_dense(final_state, Ns, excitations)

    rho = qt.ptrace(rho_full, [1, 2])

    a1 = qt.tensor(qt.destroy(Ns[1]), qt.qeye(Ns[2]))
    a2 = qt.tensor(qt.qeye(Ns[1]), qt.destroy(Ns[2]))

    a = [a1, a2]

    analytical_solution = AnalyticalSolution()
    tlist = np.linspace(0, 2 * T, nT)

    # entropies = np.zeros(tlist.shape)
    # entropies = qt.parallel_map(distribution_of_modes, tlist, progress_bar='enhanced')
    # for i, t_end in enumerate(tlist):
    #    entropies[i] = distribution_of_modes(t_end)

    plt.figure()
    plt.plot(tlist, analytical_solution.purity(Delta, Omega)(tlist), label='Purity')
    plt.plot(tlist, analytical_solution.LdagL(Delta, Omega)(tlist), '--',
             label=r'$\langle \hat{\sigma}^+ \hat{\sigma}^- \rangle$')
    # plt.plot(tlist, entropies, '-.', label='Entropy')

    peak1 = analytical_solution.find_first_peak(np.array([Delta]), np.array([Omega]))
    plt.plot([peak1.x, peak1.x], [0, 1], label='first peak')

    peak2 = analytical_solution.find_peak_of_purity(np.array([Delta]), np.array([Omega]))
    plt.plot([peak2.x, peak2.x], [0, 1], label='second peak')

    peak3 = analytical_solution.find_peak_of_LdagL(np.array([Delta]), np.array([Omega]))
    plt.plot([peak3.x, peak3.x], [0, 1], '--', label='second peak')

    peak4 = analytical_solution.find_first_valley(np.array([Delta]), np.array([Omega]))
    plt.plot([peak4.x, peak4.x], [0, 1], '--', label='second peak')

    print(peak1.success, peak2.success, peak3.success, peak4.success)

    plt.xlabel(r'Time $t$ (units of $\gamma^{-1}$)')
    plt.ylabel(r'$\hat{\rho}_{ee}(t)$ / Purity / Entropy')
    plt.legend(loc='upper right')
    plt.xlim([-0.1, 2*T])
    plt.show()

    P = np.zeros((nT, nT), dtype=np.complex128)
    for i in range(2):
        vi = vecs[i]
        ai = a[i]
        for j in range(2):
            vj = vecs[j]
            aj = a[j]
            for k in range(2):
                vk = vecs[k]
                ak = a[k]
                for n in range(2):
                    vn = vecs[n]
                    an = a[n]
                    P += (np.outer(vi * np.conjugate(vn), vj * np.conjugate(vk))
                           * qt.expect(ai.dag() @ aj.dag() @ ak @ an, rho))

    plt.pcolormesh(times, times, np.real(P))
    plt.plot([peak1.x, peak1.x], [0, T])
    plt.plot([0, T], [peak1.x, peak1.x])
    plt.plot([peak2.x, peak2.x], [0, T])
    plt.plot([0, T], [peak2.x, peak2.x])
    plt.plot([peak4.x, peak4.x], [0, T])
    plt.plot([0, T], [peak4.x, peak4.x])
    plt.plot([(peak2.x + peak4.x) / 2, (peak2.x + peak4.x) / 2], [0, T])
    plt.plot([0, T], [(peak2.x + peak4.x) / 2, (peak2.x + peak4.x) / 2])
    plt.xlabel('$t_1$')
    plt.ylabel(r'$t_2$')
    colorbar = plt.colorbar()
    plt.axis('square')
    plt.tight_layout()
    plt.show()

    rho_00 = qt.ket2dm(qt.tensor(qt.basis(Ns[1], 0), qt.basis(Ns[2], 0)))

    rho_02_20 = (a2 ** 2 - a1 ** 2).dag() / np.sqrt(2) @ rho_00 @ (a2 ** 2 - a1 ** 2) / np.sqrt(2)

    #fig = plt.figure(figsize=(32, 30))
    #qt.hinton(rho, fig=fig)
    #plt.show()
    rho_no_vac = (rho - rho_00 @ rho @ rho_00).unit()

    eigvals, eigvecs = rho.eigenstates()
    eigvals = np.flip(eigvals)
    eigvecs = np.flip(eigvecs)

    for i in range(4):
        plot_two_mode_fock_basis(eigvecs[i], 5, 5, eigvals[i])


def plot_two_mode_fock_basis(ket: qt.Qobj, N: int, M: int, eigval):
    fock_distribution = np.zeros((N, M))
    phase_distribution = np.zeros((N, M))
    dims = ket.dims[0]
    for i in range(N):
        for j in range(M):
            overlap = ket.overlap(qt.tensor(qt.basis(dims[0], i), qt.basis(dims[1], j)))
            fock_distribution[i, j] = overlap * np.conjugate(overlap)
            phase_distribution[i, j] = phase(overlap)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.matshow(fock_distribution)
    for i in range(N):
        for j in range(M):
            c = fock_distribution[j, i]
            ax.text(i, j, f'{c:.2f}', va='center', ha='center')
    plt.title(f'Fock distribution with c = {eigval:.2f}')
    plt.show()

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.matshow(phase_distribution)
    for i in range(N):
        for j in range(M):
            c = phase_distribution[j, i]
            ax.text(i, j, f'{c:.2f}', va='center', ha='center')
    plt.title(f'Fock distribution with c = {eigval:.2f}')
    plt.show()

    print(logarithmic_negativity(qt.ket2dm(ket)))


class EmitTwoPulses(QuantumSystem):
    """
    Stores the quantum system for a driven atom with output. The quantum system is defined as an SLH triple [4] which
    can be evolved in the master equation. The class takes the parameters for the atom and its drive and defines and
    stores the SLH triple. The SLH triple is computed for the serial connection of atom and two output cavities
    using the series product SLH rule [4].

    Parameters
    ----------
    us: List[np.ndarray]
        A list of the output mode arrays.
    tlist: np.ndarray
        The time array for the master equation evolution. End point is the parameter T.
    Omega: float
        The pump strength parameter.
    Delta: float
        The pump detuning from the atom transition frequency.
    Ns: list[int]
        The dimensions of the atom and output mode Hilbert space.
    excitations: int
        The maximum number of excitations for the energy restricted Hilbert space.
    """

    def __init__(self, us: List[np.ndarray], tlist: np.ndarray, Ns: List[int], rho0):
        # The number of output modes
        M = len(us)

        # Transform the pulse modes, since their mode shapes are distorted by earlier virtual cavities, see [2]
        vs, gvs = p.transform_pulses(us, tlist, is_input=True)

        # Define the output modes with a Cubic Spline so they can be evaluated at all times
        self.vs = [p.Pulse('undefined', in_going=False,
                           args=[CubicSpline(tlist, vs[i]), CubicSpline(tlist, gvs[i])]) for i in range(M)]

        # Define the energy restricted Hilbert space
        a1 = qt.tensor(qt.destroy(Ns[1]), qt.qeye(Ns[2]))
        a2 = qt.tensor(qt.qeye(Ns[1]), qt.destroy(Ns[2]))
        self.a_list = [a1, a2]
        self.I = qt.tensor(qt.qeye(Ns[1]), qt.qeye(Ns[2]))
        psi0 = rho0

        pulses = []
        options = qt.Options(nsteps=1000000000, store_states=False, store_final_state=True)
        super().__init__(psi0, pulses, tlist, options=options)

    def create_component(self) -> nw.Component:
        """
        Creates the SLH triple which is stored in a component object. The total SLH component is computed by using
        the serial product rule [4], where the two output cavities are placed in series with the atom.

        Returns
        -------
        nw.Component
            The network component which stores the SLH triple.
        """
        # Create a component for the driven atom
        driven_atom = nw.Component(S=nw.MatrixOperator(self.I), L=nw.MatrixOperator(0 * self.I),
                                   H=0 * self.I)
        total_component = driven_atom
        # Add the output mode virtual cavities in series.
        for i, v in enumerate(self.vs):
            cavity = cf.create_cavity(self.I, self.a_list[i], v.g, 0)
            total_component = nw.series_product(total_component, cavity)
        return total_component

    def get_expectation_observables(self) -> List[qt.Qobj]:
        """
        The observables for which to store the expectation values for. We store the expectation values to compare
        with the eigenvalue from the decompositions to make sure the Hilbert space dimensions are large enough.

        Returns
        -------
        list[qt.Qobj]
            List of the observables to compute and store the expectation values for.
        """
        return [ai.dag() @ ai for ai in self.a_list]

    def get_plotting_options(self) -> Any:
        """
        Plotting options it plot is set to true in the run_quantum_system function.
        """
        pulse_options = []
        adaga_content_options = [LineOptions(linetype='--', linewidth=4, color='r',
                                       label=r'$\langle \hat{a}_{i}^\dagger\hat{a}_{i} \rangle$') for _ in range(len(self.vs))]
        content_options = [LineOptions(linetype='-', linewidth=4, color='r',
                                       label=r'$\langle \hat{c}_{1}^\dagger\hat{c}_{1} \rangle$'),
                           *adaga_content_options]
        return pulse_options, content_options


if __name__ == '__main__':
    main()
