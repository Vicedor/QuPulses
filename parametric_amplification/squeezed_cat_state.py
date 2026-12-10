"""
creating-CSS-using-OPO.py

Implements the optimization procedure for finding the Coherent State Superposition (CSS) with the largest overlap with
the output squeezed Fock state from an Optical Parametric Oscillator (OPO). The CSS is of the odd type, which is
proportional to |alpha> - |- alpha>. We plot the maps of the alpha for which the overlap between the states are largest,
and we plot a map of the overlaps themselves. The Wigner functions for the squeezed Fock state and the CSS state is
also plotted for a particular parameter set.

The code implements the example given in section VI of {insert reference}.
"""
#! python3
import numpy as np
import qutip as qt
import matplotlib as mpl
import matplotlib.pyplot as plt
import os
from cmath import phase

from fontTools.ttLib.tables.T_S_I_P_ import table_T_S_I_P_

from squeezing import SqueezingSystem
from scipy.special import factorial
import pickle
from opo import OpticalParametricOscillator


M = 50  # the Hilbert space size of the output numerical quantum state


def main():
    entangled_modes_analysis()


def entangled_modes_analysis():
    r = -0.75
    Gamma = 2
    #r = 0.75
    #Gamma = 1/4
    rho_cat, rho_in = squeezed_cat_state(r, Gamma)
    print(f'norm = {rho_cat.norm()}')
    print(rho_cat.purity())
    print(np.sum(np.flip(rho_cat.eigenenergies())[:3]))
    eigvals, eigvecs = rho_cat.eigenstates()
    eigvals = np.flip(eigvals)
    eigvecs = np.flip(eigvecs)

    #plot_two_mode_fock_basis(eigvecs[0], 10, 10, eigvals[0])
    #plot_two_mode_fock_basis(eigvecs[1], 10, 10, eigvals[1])
    #plot_two_mode_fock_basis(eigvecs[2], 10, 10, eigvals[2])

    #measurement = qt.tensor(qt.ket2dm(qt.basis(M, 0)), qt.qeye(M))
    #measurement = qt.tensor(qt.ket2dm(qt.basis(M, 1)), qt.qeye(M))
    measurement = qt.tensor(qt.qeye(M), qt.ket2dm(qt.basis(M, 0)))
    #measurement = qt.tensor(qt.qeye(M), qt.ket2dm(qt.basis(M, 1)))
    adaga = qt.expect(measurement, rho_cat)

    #measured_state = measurement @ eigvecs[0] / np.sqrt(adaga)
    measured_state = measurement @ rho_cat @ measurement.dag() / adaga
    print(f'Original purity: {rho_cat.purity():.3f}')
    print(f'Projected state purity: {measured_state.purity():.3f}')

    #plot_two_mode_fock_basis(measured_state, 20, 20, adaga)

    # Find the Wigner function numerically of the states
    xvec = np.linspace(-5, 5, 200)
    w_meas1 = qt.wigner(qt.ptrace(measured_state, 0), xvec, xvec)
    w_meas2 = qt.wigner(rho_in, xvec, xvec)
    w_cat1 = qt.wigner(qt.ptrace(rho_cat, 0), xvec, xvec)
    w_cat2 = qt.wigner(qt.ptrace(rho_cat, 1), xvec, xvec)

    # Find the range of values for the plot
    w_max = max(w_meas1.max(), w_meas2.max(), w_cat1.max(), w_cat2.max())
    w_min = min(w_meas1.min(), w_meas2.min(), w_cat1.min(), w_cat2.min())
    w_abs = max(abs(w_max), abs(w_min))

    # Normalize the colours in the plot, such that 0 is white
    nrm = mpl.colors.Normalize(w_min * w_abs / abs(w_min), w_max * w_abs / abs(w_max))

    # Plot the Wigner functions
    fig, axs = plt.subplots(2, 2, figsize=(12, 12), sharex=True, sharey=True)
    axs[0, 0].contourf(xvec, xvec, w_cat1, 100, cmap=mpl.cm.RdBu, norm=nrm)
    axs[0, 1].contourf(xvec, xvec, w_cat2, 100, cmap=mpl.cm.RdBu, norm=nrm)
    axs[1, 0].contourf(xvec, xvec, w_meas1, 100, cmap=mpl.cm.RdBu, norm=nrm)
    axs[1, 1].contourf(xvec, xvec, w_meas2, 100, cmap=mpl.cm.RdBu, norm=nrm)
    for i in range(2):
        for j in range(2):
            axs[i, j].set_aspect('equal')

    sm = mpl.cm.ScalarMappable(norm=nrm, cmap=mpl.cm.RdBu)
    sm.set_array([])  # required – the array itself isn’t used

    fig.suptitle(rf'Prob. = {adaga:.2f}')

    cbar = fig.colorbar(
        sm,
        ax=axs,  # attach to all contour axes
        location='right',
        shrink=1,  # make it a bit shorter than the full height
        pad=0.02,  # distance from the figure edge
    )
    plt.savefig('heralded_squeezed_cat_state.png')
    plt.show()


def squeezed_cat_state(xi: complex = None, Gamma: float = None) -> qt.Qobj:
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
    alpha = np.sqrt(2)  # Schrödinger cat state amplitude
    Delta = 0           # detuning between the parametric oscillators and the input pulse

    # Array of frequencies for the relevant spectrum
    omegas = np.linspace(-8000, 8000, 1000000)

    # A one-sided exponential input pulse in frequency domain
    u = lambda omega: np.sqrt(Gamma / (2 * np.pi)) * (1j * omega + Gamma / 2) / (omega ** 2 + Gamma ** 2 / 4)

    # Create an OPO with the given parameters
    opo = OpticalParametricOscillator(gamma, xi, Delta)

    # Transform the input pulse by F and G
    zeta_u, xi_u, fu, gu = opo.get_fu_and_gu(omegas, u)

    # Creation operator for a cat state
    def f(au: qt.Qobj, audag: qt.Qobj) -> tuple[qt.Qobj, qt.Qobj]:
        """
        Creates a Schrödinger cat state in a given mode under the action upon the vacuum state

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
        D = (alpha * audag - np.conjugate(alpha) * au).expm()
        # even cat:
        #return (D + D.dag()) / np.sqrt(2 * (1 + np.exp(- 2 * alpha * np.conjugate(alpha))))
        # odd cat:
        return (D - D.dag()) / np.sqrt(2 * (1 - np.exp(- 2 * alpha * np.conjugate(alpha))))

    # Initialize the squeezing system with the system parameters
    ss = SqueezingSystem(f, M, u, fu, gu, zeta_u, xi_u, omegas)

    # Compute the output modes (two modes when the input is in a fock state)
    v1, v2 = ss.get_output_modes()

    # Transform the output pulses by F and G
    zeta_v1, xi_v1, zeta_v2, xi_v2, fv1, gv1, fv2, gv2 = opo.get_fv_and_gv(omegas, [v1, v2])

    # Obtain the full density matrix of the squeezed fock state
    rho_squeezed_cat_state = ss.get_squeezed_output_state([v1, v2], [fv1, fv2], [gv1, gv2],
                                                           [zeta_v1, zeta_v2], [xi_v1, xi_v2])

    rho_input_state = ss.get_input_state()

    return rho_squeezed_cat_state, rho_input_state


if __name__ == '__main__':
    main()
