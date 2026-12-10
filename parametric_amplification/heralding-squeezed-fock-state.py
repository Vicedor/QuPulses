"""
heralding-squeezed-fock-state.py

Implements the squeezing transformation of a single photon input quantum state in an exponential input mode. Two output
modes has a combined quantum state that depends on the input quantum state, which we label modes v1 and v2. After
computing the quantum state in these two modes, we perform a heralding procedure, where we herald upon a vacuum state
in mode v2. This heralding procedure improves the purity of the quantum state of the v1 mode, at the disadvantage of
being a probabilistic procedure.

The code implements the example given in section VI of {insert reference}.
"""
#! python3
import numpy as np
import qutip as qt
import matplotlib as mpl
import matplotlib.pyplot as plt
import os
import pickle

from squeezing import SqueezingSystem
from scipy.special import factorial
from opo import OpticalParametricOscillator


M = 50  # the Hilbert space size of the output numerical quantum state
file = r'heralding_squeezed_fock_state.pkl'
overwrite = True

measurement = qt.tensor(qt.qeye(M), qt.ket2dm(qt.basis(M, 0)))


def main():
    # If the file does not exist or overwrite is enabled, calculate the maps and save them to the file
    if not os.path.exists(file) or overwrite:
        generate_heralding_probability_as_function_of_xi()

    plot_heralding_probability_as_function_of_xi()
    plot_wigner_functions_before_and_after_heralding()


def plot_wigner_functions_before_and_after_heralding():
    r = -0.75
    Gamma = 2
    #rho_fock, rho_in = squeezed_fock_state(r, Gamma)
    rho_fock, rho_in = squeezed_cat_state(r, Gamma)
    print('Initial purity of total state: ', rho_fock.purity())

    measurement = qt.tensor(qt.qeye(M), qt.ket2dm(qt.basis(M, 0)))
    P0 = qt.expect(measurement, rho_fock)

    measured_state = measurement @ rho_fock @ measurement.dag() / P0
    print(f'Original purity: {qt.ptrace(rho_fock, 0).purity():.3f}')
    print(f'Projected state purity: {measured_state.purity():.3f}')
    print(f'Probability to measure vacuum: {P0}')

    # Find the Wigner function numerically of the states
    xvec = np.linspace(-5, 5, 200)
    w_input = qt.wigner(rho_in, xvec, xvec)
    w_original_v1 = qt.wigner(qt.ptrace(rho_fock, 0), xvec, xvec)
    w_original_v2 = qt.wigner(qt.ptrace(rho_fock, 1), xvec, xvec)
    w_measured = qt.wigner(qt.ptrace(measured_state, 0), xvec, xvec)

    # Find the range of values for the plot
    w_max = max(w_input.max(), w_original_v1.max(), w_original_v2.max(), w_measured.max())
    w_min = min(w_input.min(), w_original_v1.min(), w_original_v2.min(), w_measured.min())
    w_abs = max(abs(w_max), abs(w_min))

    # Normalize the colours in the plot, such that 0 is white
    nrm = mpl.colors.Normalize(w_min * w_abs / abs(w_min), w_max * w_abs / abs(w_max))

    # Plot the Wigner functions
    fig, axs = plt.subplots(2, 2, figsize=(12, 12), sharex=True, sharey=True)
    axs[0, 0].contourf(xvec, xvec, w_input, 100, cmap=mpl.cm.RdBu, norm=nrm)
    axs[0, 1].contourf(xvec, xvec, w_original_v1, 100, cmap=mpl.cm.RdBu, norm=nrm)
    axs[1, 0].contourf(xvec, xvec, w_original_v2, 100, cmap=mpl.cm.RdBu, norm=nrm)
    axs[1, 1].contourf(xvec, xvec, w_measured, 100, cmap=mpl.cm.RdBu, norm=nrm)
    for i in range(2):
        for j in range(2):
            axs[i, j].set_aspect('equal')

    sm = mpl.cm.ScalarMappable(norm=nrm, cmap=mpl.cm.RdBu)
    sm.set_array([])  # required – the array itself isn’t used

    fig.suptitle(rf'Prob. = {P0:.2f}')

    cbar = fig.colorbar(
        sm,
        ax=axs,  # attach to all contour axes
        location='right',
        shrink=1,  # make it a bit shorter than the full height
        pad=0.02,  # distance from the figure edge
    )
    plt.savefig('heralded_squeezed_fock_state.png')
    plt.show()


def generate_heralding_probability_as_function_of_xi():
    xi = -np.linspace(0.1, 10, 250)

    # Create an array for the squeezed fock states
    out_array = np.zeros((len(xi), 3), dtype=np.complex128)[7:15]
    shape = out_array.shape

    # Calculate the output squeezed fock in a parallel routine
    out_list = qt.parallel_map(compute_P0_and_purities, xi[7:15], progress_bar='enhanced')
    out_array = np.array(out_list).reshape(shape)

    P0s_new = out_array[:, 0]
    original_purities_new = out_array[:, 1]
    purities_new = out_array[:, 2]

    with open(file, 'rb') as f:
        dic = pickle.load(f)

    xi = dic['xis']
    P0s = dic['P0s']
    original_purities = dic['original purities']
    purities = dic['purities']

    P0s[7:15] = P0s_new
    original_purities[7:15] = original_purities_new
    purities[7:15] = purities_new

    with open(file, 'wb') as f:
        pickle.dump({'xis': xi, 'P0s': P0s, 'original purities': original_purities, 'purities': purities}, f)


def compute_P0_and_purities(r: float):
    Gamma = 2
    try:
        rho_fock, _ = squeezed_fock_state(r, Gamma)

        P0 = qt.expect(measurement, rho_fock)

        measured_state = measurement @ rho_fock @ measurement.dag() / P0

        return [P0, qt.ptrace(rho_fock, 0).purity(), measured_state.purity()]
    except Exception:
        return [0, 0, 0]


def plot_heralding_probability_as_function_of_xi():
    with open(file, 'rb') as f:
        dic = pickle.load(f)

    xi = dic['xis']
    P0s = dic['P0s']
    original_purities = dic['original purities']
    purities = dic['purities']

    print(xi)

    plt.figure()
    plt.plot(-xi, P0s, label='P0s')
    plt.plot(-xi, original_purities, label='original purities')
    plt.plot(-xi, purities, label='purities')
    plt.legend()
    plt.xlabel(r'$-\xi$')
    plt.xlim([-0.1, 1.1])
    plt.ylim([-0.1, 1.1])
    plt.show()


def squeezed_fock_state(xi: complex = None, Gamma: float = None) -> tuple[qt.Qobj, qt.Qobj]:
    """
    Calculates the output squeezed Fock state of an OPO irradiation by an exponential pulse shape with decay rate Gamma.

    Parameters
    ----------
    xi: complex
        The driving strength of the OPO.
    Gamma: float
        The decay rate of the input pulse shape, u(t) = sqrt(Gamma) exp(-Gamma t / 2).

    Returns
    -------
    Qobj
        The quantum object that represents the two-mode output quantum state of the OPO.
    """
    # Physical parameters
    if Gamma is None:
        Gamma = 0.25
    gamma = 1           # decay rate of the open quantum system
    if xi is None:
        xi = 0.22           # amplitude strength of the parametric oscillator
    n     = 1           # number of photons in the fock state
    Delta = 0           # detuning between the parametric oscillators and the input pulse

    # A one-sided exponential input pulse in frequency domain
    u = lambda omega: np.sqrt(Gamma / (2 * np.pi)) * (1j * omega + Gamma / 2) / (omega ** 2 + Gamma ** 2 / 4)

    # Create an OPO with the given parameters
    opo = OpticalParametricOscillator(gamma, xi, Delta)

    # Transform the input pulse by F and G
    zeta_u, xi_u, fu, gu = opo.get_fu_and_gu(u)

    # Creation operator for a fock state
    def f(au: qt.Qobj, audag: qt.Qobj) -> qt.Qobj:
        """
        Creates a Fock state in a given mode under the action upon the vacuum state

        Parameters
        ----------
        au : qt.Qobj
            The annihilation operator of the mode
        audag : qt.Qobj
            The creation operator of the mode

        Returns
        -------
        qt.Qobj
            The cat state operator
        """
        return audag ** n / np.sqrt(factorial(n))

    # Initialize the squeezing system with the system parameters
    ss = SqueezingSystem(f, M, u, fu, gu, zeta_u, xi_u)

    # Compute the output modes (two modes when the input is in a fock state)
    v1, v2 = ss.get_output_modes()

    # Transform the output pulses by F and G
    zeta_v1, xi_v1, zeta_v2, xi_v2, fv1, gv1, fv2, gv2 = opo.get_fv_and_gv([v1, v2])

    # Obtain the full density matrix of the squeezed fock state
    rho_squeezed_fock_state = ss.get_squeezed_output_state([v1, v2], [fv1, fv2], [gv1, gv2],
                                                           [zeta_v1, zeta_v2], [xi_v1, xi_v2])

    rho_input_state = ss.get_input_state()

    return rho_squeezed_fock_state, rho_input_state


def squeezed_cat_state(xi: complex = None, Gamma: float = None) -> tuple[qt.Qobj, qt.Qobj]:
    """
    Calculates the output squeezed Fock state of an OPO irradiation by an exponential pulse shape with decay rate Gamma.

    Parameters
    ----------
    xi: complex
        The driving strength of the OPO.
    Gamma: float
        The decay rate of the input pulse shape, u(t) = sqrt(Gamma) exp(-Gamma t / 2).

    Returns
    -------
    Qobj
        The quantum object that represents the two-mode output quantum state of the OPO.
    """
    # Physical parameters
    if Gamma is None:
        Gamma = 0.25
    gamma = 1           # decay rate of the open quantum system
    if xi is None:
        xi = 0.22       # amplitude strength of the parametric oscillator
    alpha  = np.sqrt(2) # displacement of coherent state
    Delta = 0           # detuning between the parametric oscillators and the input pulse

    # A one-sided exponential input pulse in frequency domain
    u = lambda omega: np.sqrt(Gamma / (2 * np.pi)) * (1j * omega + Gamma / 2) / (omega ** 2 + Gamma ** 2 / 4)

    # Create an OPO with the given parameters
    opo = OpticalParametricOscillator(gamma, xi, Delta)

    # Transform the input pulse by F and G
    zeta_u, xi_u, fu, gu = opo.get_fu_and_gu(u)

    # Creation operator for a fock state
    def f(au: qt.Qobj, audag: qt.Qobj) -> qt.Qobj:
        """
        Creates a Fock state in a given mode under the action upon the vacuum state

        Parameters
        ----------
        au : qt.Qobj
            The annihilation operator of the mode
        audag : qt.Qobj
            The creation operator of the mode

        Returns
        -------
        qt.Qobj
            The cat state operator
        """
        dplus = (alpha * audag - np.conjugate(alpha) * au).expm()
        dminus = (- alpha * audag + np.conjugate(alpha) * au).expm()
        return (dplus - dminus) / np.sqrt(2 * (1 - np.exp(-2* alpha * np.conjugate(alpha))))

    # Initialize the squeezing system with the system parameters
    ss = SqueezingSystem(f, M, u, fu, gu, zeta_u, xi_u)

    # Compute the output modes (two modes when the input is in a fock state)
    v1, v2 = ss.get_output_modes()

    # Transform the output pulses by F and G
    zeta_v1, xi_v1, zeta_v2, xi_v2, fv1, gv1, fv2, gv2 = opo.get_fv_and_gv([v1, v2])

    # Obtain the full density matrix of the squeezed fock state
    rho_squeezed_cat_state = ss.get_squeezed_output_state([v1, v2], [fv1, fv2], [gv1, gv2],
                                                           [zeta_v1, zeta_v2], [xi_v1, xi_v2])

    rho_input_state = ss.get_input_state()

    return rho_squeezed_cat_state, rho_input_state



if __name__ == '__main__':
    main()
