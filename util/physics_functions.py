"""
Implements several physics functions often used
"""
import time
import sys
import qutip as qt
import numpy as np
from scipy.integrate import trapezoid
from scipy.linalg import sqrtm
import SLH.network as nw
from util.quantumsystem import QuantumSystem
import util.plots as plots
from util.plots import SubPlotOptions, LineOptions
from typing import Callable, List, Any, Tuple, Optional, Union


def autocorrelation(f: Union[qt.Qobj, qt.QobjEvo, Callable[[float, any], qt.Qobj]], psi: qt.Qobj, c_ops: List[qt.Qobj],
                    times: np.ndarray, a_op: Union[qt.Qobj, qt.QobjEvo], b_op: Union[qt.Qobj, qt.QobjEvo],
                    old_method = False, options=None) -> np.ndarray:
    """
    Calculates the autocorrelation function (eq. 14 in long Kiilerich) as a matrix of t and t'. The a_op and b_op must
    be time-dependent QobjEvo operators. For non-time dependent operators, use qutips own correlation functions
    :param f: Something to evaluate a quantum system, either Hamiltonian or Liouvillian
    :param psi: The initial state
    :param c_ops: Optional collapse operators to apply during integration of master equation
    :param times: An array of the times to evaluate the autocorrelation function
    :param a_op: The rightmost operator in the autocorrelation function
    :param b_op: The leftmost operator in the autocorrelation function
    :return: A matrix of the autocorrelation function evaluated at t and t'
    """
    if type(f) is qt.Qobj and not old_method:
        L = qt.liouvillian(H=f, c_ops=c_ops)
        vec_rho = qt.operator_to_vector(qt.ket2dm(psi))
        eig_vals, right_vecs_qobj = L.eigenstates()
        right_vecs = np.zeros((eig_vals.shape[0], eig_vals.shape[0]), dtype=np.complex128)
        for i in range(eig_vals.shape[0]):
            right_vecs[i, :] = right_vecs_qobj[i].full().T[0]

        Right = qt.Qobj(right_vecs, dims=L.dims)
        Left = Right.trans().inv()

        a_op_super = qt.spre(a_op)
        b_op_super = qt.spre(b_op)

        identity_vector = qt.operator_to_vector(qt.qeye(dimensions=f.shape[0]))

        T = (identity_vector.trans() * b_op_super * Right.trans()).full()
        S = (Left * vec_rho).full()
        B = (Left * a_op_super * Right.trans()).full()
        C = np.exp(np.outer(times, eig_vals))
        D = np.exp(-np.outer(times, eig_vals))

        out = np.einsum('xj,bj,ai,aj,ji,ix->ab', T, C, C, D, B, S)
        out *= np.tri(*out.shape).T
        out = out + out.conjugate().T
        out = out - np.diag(np.diagonal(out)) / 2
        return out

    else:
        result: qt.solver.Result = integrate_master_equation(f=f, psi=psi, c_ops=c_ops, e_ops=[], times=times,
                                                             verbose='', options=options)
        rhos: np.ndarray = result.states
        autocorr_matrix = np.zeros((len(times), len(times)), dtype=np.complex128)

        def b_op_t(t: float, state) -> float:
            return qt.expect(b_op(t), state)

        if isinstance(a_op, qt.QobjEvo) and isinstance(b_op, qt.QobjEvo):
            psis: List[qt.Qobj] = [a_op(times[t_idx]) * rho for t_idx, rho in enumerate(rhos)]
            b_op_choice = b_op_t
        elif isinstance(a_op, qt.QobjEvo):
            psis: List[qt.Qobj] = [a_op(times[t_idx]) * rho for t_idx, rho in enumerate(rhos)]
            b_op_choice = b_op
        elif isinstance(b_op, qt.QobjEvo):
            psis: List[qt.Qobj] = [a_op * rho for t_idx, rho in enumerate(rhos)]
            b_op_choice = b_op_t
        else:
            psis: List[qt.Qobj] = [a_op * rho for t_idx, rho in enumerate(rhos)]
            b_op_choice = b_op

        for t_idx in range(len(rhos)):
            sys.stdout.write("\r" + "Iteration " + str(t_idx) + " out of " + str(len(times)))
            ex = integrate_master_equation(f=f, psi=psis[t_idx], c_ops=c_ops,
                                           e_ops=[b_op_choice], times=times[t_idx:], verbose='').expect[0]
            autocorr_matrix[t_idx, t_idx:] = ex
            autocorr_matrix[t_idx:, t_idx] = np.conjugate(ex)
            sys.stdout.flush()
        print("\n")
        return autocorr_matrix


def takagi_correlation(f: Union[qt.Qobj, qt.QobjEvo, Callable[[float, any], qt.Qobj]], psi: qt.Qobj, c_ops: List[qt.Qobj],
                    times: np.ndarray, a_op: Union[qt.Qobj, qt.QobjEvo], b_op: Union[qt.Qobj, qt.QobjEvo],
                    old_method = False) -> np.ndarray:
    """
    Calculates the autocorrelation function (eq. 14 in long Kiilerich) as a matrix of t and t'. The a_op and b_op must
    be time-dependent QobjEvo operators. For non-time dependent operators, use qutips own correlation functions
    :param f: Something to evaluate a quantum system, either Hamiltonian or Liouvillian
    :param psi: The initial state
    :param c_ops: Optional collapse operators to apply during integration of master equation
    :param times: An array of the times to evaluate the autocorrelation function
    :param a_op: The rightmost operator in the autocorrelation function
    :param b_op: The leftmost operator in the autocorrelation function
    :return: A matrix of the autocorrelation function evaluated at t and t'
    """
    if type(f) is qt.Qobj and not old_method:
        L = qt.liouvillian(H=f, c_ops=c_ops)
        vec_rho = qt.operator_to_vector(qt.ket2dm(psi))
        eig_vals, right_vecs_qobj = L.eigenstates()
        right_vecs = np.zeros((eig_vals.shape[0], eig_vals.shape[0]), dtype=np.complex128)
        for i in range(eig_vals.shape[0]):
            right_vecs[i, :] = right_vecs_qobj[i].full().T[0]

        Right = qt.Qobj(right_vecs, dims=L.dims)
        Left = Right.trans().inv()

        a_op_super = qt.spre(a_op)
        b_op_super = qt.spre(b_op)

        identity_vector = qt.operator_to_vector(qt.qeye(dimensions=f.shape[0]))

        T = (identity_vector.trans() * b_op_super * Right.trans()).full()
        S = (Left * vec_rho).full()
        B = (Left * a_op_super * Right.trans()).full()
        C = np.exp(np.outer(times, eig_vals))
        D = np.exp(-np.outer(times, eig_vals))

        out = np.einsum('xj,bj,ai,aj,ji,ix->ab', T, C, C, D, B, S)
        out *= np.tri(*out.shape).T
        out = out + out.T
        out = out - np.diag(np.diagonal(out)) / 2
        return out

    else:
        result: qt.solver.Result = integrate_master_equation(f=f, psi=psi, c_ops=c_ops, e_ops=[], times=times,
                                                             verbose='')
        rhos: np.ndarray = result.states
        autocorr_matrix = np.zeros((len(times), len(times)), dtype=np.complex128)

        def b_op_t(t: float, state) -> float:
            return qt.expect(b_op(t), state)

        if isinstance(a_op, qt.QobjEvo) and isinstance(b_op, qt.QobjEvo):
            psis: List[qt.Qobj] = [a_op(times[t_idx]) * rho for t_idx, rho in enumerate(rhos)]
            b_op_choice = b_op_t
        elif isinstance(a_op, qt.QobjEvo):
            psis: List[qt.Qobj] = [a_op(times[t_idx]) * rho for t_idx, rho in enumerate(rhos)]
            b_op_choice = b_op
        elif isinstance(b_op, qt.QobjEvo):
            psis: List[qt.Qobj] = [a_op * rho for t_idx, rho in enumerate(rhos)]
            b_op_choice = b_op_t
        else:
            psis: List[qt.Qobj] = [a_op * rho for t_idx, rho in enumerate(rhos)]
            b_op_choice = b_op

        for t_idx in range(len(rhos)):
            sys.stdout.write("\r" + "Iteration " + str(t_idx) + " out of " + str(len(times)))
            ex = integrate_master_equation(f=f, psi=psis[t_idx], c_ops=c_ops,
                                           e_ops=[b_op_choice], times=times[t_idx:], verbose='').expect[0]
            autocorr_matrix[t_idx, t_idx:] = ex
            autocorr_matrix[t_idx:, t_idx] = ex
            sys.stdout.flush()
        print("\n")
        return autocorr_matrix


def get_autocorrelation_function(system: nw.Component, psi: qt.Qobj, a_op: qt.QobjEvo,
                                 b_op: qt.QobjEvo, times: np.ndarray, old_method = False) -> np.ndarray:
    """
    Calculates the autocorrelation function given a system liouvillian, an initial state and the two system operators in
    the autocorrelation function
    :param liouvillian: The system liouvillian for time-evolution
    :param psi: The initial state for the system
    :param a_op: The time-dependent rightmost operator in the autocorrelation function
    :param b_op: The time-dependent leftmost operator in the autocorrelation function
    :param times: An array of the times to evaluate the autocorrelation function
    :return: The matrix of autocorrelation function values (size times x times)
    """
    #print("Starting to calculate autocorrelation function")
    t2 = time.time()
    if system.is_L_temp_dep():
        autocorr_mat = autocorrelation(system.liouvillian, psi, c_ops=[], times=times, a_op=a_op, b_op=b_op, old_method=old_method)
    else:
        H = system.H
        autocorr_mat = autocorrelation(H, psi, c_ops=system.get_Ls(), times=times, a_op=a_op, b_op=b_op, old_method=old_method)
    #print(f"Finished in {time.time() - t2} seconds!")
    return autocorr_mat


def get_takagi_function(system: nw.Component, psi: qt.Qobj, a_op: qt.QobjEvo,
                                 b_op: qt.QobjEvo, times: np.ndarray, old_method = False) -> np.ndarray:
    """
    Calculates the autocorrelation function given a system liouvillian, an initial state and the two system operators in
    the autocorrelation function
    :param liouvillian: The system liouvillian for time-evolution
    :param psi: The initial state for the system
    :param a_op: The time-dependent rightmost operator in the autocorrelation function
    :param b_op: The time-dependent leftmost operator in the autocorrelation function
    :param times: An array of the times to evaluate the autocorrelation function
    :return: The matrix of autocorrelation function values (size times x times)
    """
    #print("Starting to calculate autocorrelation function")
    t2 = time.time()
    if system.is_L_temp_dep():
        autocorr_mat = takagi_correlation(system.liouvillian, psi, c_ops=[], times=times, a_op=a_op, b_op=b_op, old_method=old_method)
    else:
        H = system.H
        autocorr_mat = takagi_correlation(H, psi, c_ops=system.get_Ls(), times=times, a_op=a_op, b_op=b_op, old_method=old_method)
    #print(f"Finished in {time.time() - t2} seconds!")
    return autocorr_mat


def convert_autocorr_mat_to_vals_and_vecs(autocorr_mat, times: np.ndarray, n: Optional[int] = None,
                                          trim: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    vals, vecs = np.linalg.eig(autocorr_mat)
    return convert_vals_and_vecs(vals, vecs, times, n=n, trim=trim)


def takagi(autocorr_matrix: np.ndarray, tlist: np.ndarray, n: Optional[int] = None,
           trim: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    U, vals, Vdag = np.linalg.svd(autocorr_matrix)
    vecs = U @ sqrtm((U.T @ Vdag.conjugate().T).conjugate())
    return convert_vals_and_vecs(vals, vecs, tlist, n=n, trim=trim)


def convert_vals_and_vecs(vals, vecs, tlist, n: Optional[int] = None,
                          trim: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    if n is None:
        n = 10
        trim = True

    vecs = vecs[:, :n].T
    vals = vals[:n]
    vecs = np.flip(vecs[vals.argsort()], 0)
    vals = np.flip(np.sort(vals))

    vecs_int = trapezoid(vecs * np.conjugate(vecs), tlist, axis=1)
    vals = vals * vecs_int
    vecs = (vecs.T / np.sqrt(vecs_int)).T

    if trim:
        keep_mask = vals >= 0.001
        vecs = vecs[keep_mask, :]
        vals = vals[keep_mask]
    return vals, vecs


def integrate_master_equation(f: Union[qt.Qobj, qt.QobjEvo, Callable[[float, any], qt.Qobj]], psi: qt.Qobj,
                              c_ops: List[qt.Qobj], e_ops: List[qt.Qobj], times: np.ndarray,
                              options: qt.Options = qt.Options(nsteps=1000000000, store_states=1, atol=1e-8, rtol=1e-6),
                              verbose: str = 'enhanced') -> qt.solver.Result:
    """
    Integrates the master equation for the system specifications specified in the setup.py file
    :param f: Something to evaluate a quantum system, either Hamiltonian or Liouvillian
    :param psi: The initial state as a ket
    :param c_ops: The collapse operators for the system
    :param e_ops: The observables to be tracked during the time-evolution
    :param times: An array of the times to evaluate the observables at
    :param options: The options for the integrator, as a qutip Options object
    :param verbose: Whether to display a progress bar or not. Default: True
    :return: The expectation values of the number operators for the ingoing pulse, outgoing pulse and system excitations
             in that order
    """
    output = qt.mesolve(f, psi, tlist=times, c_ops=c_ops, e_ops=e_ops, progress_bar=verbose, options=options)
    return output


def calculate_expectations_and_states(system: nw.Component, psi: qt.Qobj,
                                      e_ops: List[Union[qt.Qobj, Callable[[float, Any], float]]],
                                      times, options, verbose: str='enhanced') -> qt.solver.Result:
    """
    Calculates the expectation values and states at all times for a given SLH-component and some operators, by
    time-evolving the system Hamiltonian
    :param system: The SLH-component for the system
    :param psi: The initial state for the system
    :param e_ops: The operators to get expectation values of
    :param times: An array of the times to get the expectation values and the states
    :param options: The options for the integrator, as a qutip Options object
    :param verbose: Whether to display a progress bar or not. Default: True
    :return: A QuTiP result class, containing the expectation values and states at all times
    """
    t1 = time.time()
    if system.is_L_temp_dep():
        result = integrate_master_equation(system.liouvillian, psi, c_ops=[], e_ops=e_ops, times=times,
                                           options=options, verbose=verbose)
    else:
        H = system.H
        result = integrate_master_equation(H, psi, c_ops=system.get_Ls(), e_ops=e_ops, times=times, options=options,
                                           verbose=verbose)
    return result


def quantum_trajectory_method(H: Union[qt.Qobj, qt.QobjEvo],
                              Ls: List[Union[qt.Qobj, qt.QobjEvo]],
                              Ls_mon: List[Union[qt.Qobj, qt.QobjEvo]],
                              psi: qt.Qobj,
                              e_ops: List[Union[qt.Qobj, qt.QobjEvo]],
                              times: np.ndarray, n: int) -> List[qt.solver.Result]:
    """
    Performs the quantum trajectory method, where each loss of quantum content is accounted for (see Niels Munch
    Mikkelsen's Bachelor thesis)
    :param H: The Hamiltonian to time-evolve. Use QObjEvo if time-dependent
    :param Ls: List of the Lindblad loss terms not monitored. Use QObjEvo if time-dependent
    :param Ls_mon: List of the Lindblad loss terms that are monitored. These terms are monitored for how many quanta
                   decays through these channels Use QObjEvo if time-dependent
    :param psi: The initial state
    :param e_ops: A list of observables to take expectation value of at each time step. Use QObjEvo if time-dependent
    :param times: A list of the times to evaluate state and expectation values at
    :param n: The total number of lost quanta to be accounted for
    :return: A list of qutip Result objects for each n
    """
    if psi.isket:
        dm = qt.ket2dm(psi)  # Density matrix of initial state
    else:
        dm = psi

    time_dep_H = isinstance(H, qt.QobjEvo)
    time_dep_Ls = [False for _ in Ls]
    time_dep_Ls_mon = [False for _ in Ls_mon]
    for l, L in enumerate(Ls):
        time_dep_Ls[l] = isinstance(L, qt.QobjEvo)
    for l, L_mon in enumerate(Ls_mon):
        time_dep_Ls_mon[l] = isinstance(L_mon, qt.QobjEvo)

    T = times[-1]
    nT = len(times)
    dt = T/nT

    rho_ks = [0]
    results = []

    for i in range(n + 1):
        res = qt.solver.Result()
        res.times = times
        rho_t = [0 for _ in range(nT + 1)]
        if i == 0:
            rho_t[0] = dm
        else:
            rho_t[0] = dm*0
        e_ops_t = [[None for _ in range(nT)] for _ in e_ops]

        for j, t in enumerate(times):
            if time_dep_H:
                Ht: qt.Qobj = H(t)
            else:
                Ht: qt.Qobj = H
            Lts = [L(t) if time_dep_Ls[l] else L for l, L in enumerate(Ls)]
            Lts_mon = [L_mon(t) if time_dep_Ls_mon[l] else L_mon for l, L_mon in enumerate(Ls_mon)]

            rho_k = rho_ks[-1]
            rho = rho_t[j]
            if isinstance(rho_k, list):
                rho_k = rho_k[j]

            out: qt.Qobj = 1j * qt.commutator(Ht, rho, 'normal')
            for Lt in Lts:
                out += 0.5 * qt.commutator(Lt.dag()*Lt, rho, 'anti')
                out -= Lt * rho * Lt.dag()
            for Lt_mon in Lts_mon:
                out += 0.5 * qt.commutator(Lt_mon.dag()*Lt_mon, rho, 'anti')
                out -= Lt_mon * rho_k * Lt_mon.dag()
            rho_t[j + 1] = rho_t[j] - dt*out

            for k, e in enumerate(e_ops):
                if isinstance(e, qt.QobjEvo):
                    e_ops_t[k][j] = qt.expect(rho_t[j], e(t))
                else:
                    e_ops_t[k][j] = qt.expect(rho_t[j], e)

        res.states = rho_t[0:nT]
        res.expect = e_ops_t
        rho_ks.append(rho_t)
        results.append(res)
    return results


"""Functions for running Quantum Systems"""


def run_quantum_system(quantum_system: QuantumSystem, plot: bool = True, verbose: str = 'enhanced') -> qt.solver.Result:
    """
    Runs an interferometer, with an SLH-component, pulse-shapes and initial states along with some defined operators
    to get expectation values of. Plots the final result
    :param quantum_system: The interferometer to time-evolve
    :param plot: Boolean of whether to plot the result
    :param verbose: Whether to display a progress bar or not. Default: enhanced
    :return: A qutip Result-object with the result of the simulation
    """
    pulses = quantum_system.pulses
    psi0 = quantum_system.psi0
    times = quantum_system.times
    options = quantum_system.options
    pulse_options, content_options = quantum_system.get_plotting_options()
    total_system: nw.Component = quantum_system.create_component()
    e_ops: Union[List[qt.Qobj], Callable] = quantum_system.get_expectation_observables()

    # Test plotting options
    assert len(pulse_options) == len(pulses)
    if isinstance(e_ops, Callable):
        # TODO: Implement check of length of output from function
        pass
    else:
        assert len(e_ops) == len(content_options)

    result: qt.solver.Result = calculate_expectations_and_states(total_system, psi0, e_ops, times, options, verbose)

    if isinstance(e_ops, Callable):
        result._expect = convert_time_dependent_e_ops_list(result, times)

    if plot:
        plots.plot_system_contents(times, pulses, pulse_options, result.expect, content_options)

    return result


def run_autocorrelation(interferometer: QuantumSystem, n: int = 6, idx: Optional[Union[int, List[int]]] = None,
                        trim: bool = False, plot: bool = True, old_method = False) -> Tuple[List[List[float]], List[List[np.ndarray]]]:
    """
    Calculates the autocorrelation functions on all output channels of an interferometer, to find the pulse modes and
    content of the pulse mode at each interferometer output
    :param interferometer: The interferometer to find the output from
    :param n: The number of most populated orthogonal output modes to produce
    :param idx: An optional list of indices for which output channels to compute the autocorrelation for
    :param trim: Whether to trim modes with less than 0.001 photons
    :param plot: Whether to plot the autocorrelation matrix and the modes and eigenvalues
    """
    psi0 = interferometer.psi0
    times = interferometer.times
    total_system: nw.Component = interferometer.create_component()

    Ls: List[qt.QobjEvo] = total_system.get_Ls()
    if idx is not None:
        if type(idx) is int:
            idx = [idx]
        Ls = [Ls[i] for i in idx]
    vals_in_arms: List[List[float]] = []
    vecs_in_arms: List[List[np.ndarray]] = []
    for L in Ls:
        autocorr_mat: np.ndarray = get_autocorrelation_function(total_system, psi0, a_op=L, b_op=L.dag(), times=times,
                                                                old_method=old_method)
        vals, vecs = convert_autocorr_mat_to_vals_and_vecs(autocorr_mat, times, n=n, trim=trim)
        vals_in_arms.append(vals)
        vecs_in_arms.append(vecs)
        if plot:
            plots.plot_autocorrelation(autocorr_mat=autocorr_mat, vs=vecs, eigs=vals, times=times)
    return vals_in_arms, vecs_in_arms


def run_takagi(interferometer: QuantumSystem, n: int = 6, idx: Optional[Union[int, List[int]]] = None,
               trim: bool = False, plot: bool = True, old_method = False) -> Tuple[List[List[float]], List[List[np.ndarray]]]:
    """
    Calculates the autocorrelation functions on all output channels of an interferometer, to find the pulse modes and
    content of the pulse mode at each interferometer output
    :param interferometer: The interferometer to find the output from
    :param n: The number of most populated orthogonal output modes to produce
    :param idx: An optional list of indices for which output channels to compute the autocorrelation for
    :param trim: Whether to trim modes with less than 0.001 photons
    :param plot: Whether to plot the autocorrelation matrix and the modes and eigenvalues
    """
    psi0 = interferometer.psi0
    times = interferometer.times
    total_system: nw.Component = interferometer.create_component()

    Ls: List[qt.QobjEvo] = total_system.get_Ls()
    if idx is not None:
        if type(idx) is int:
            idx = [idx]
        Ls = [Ls[i] for i in idx]
    vals_in_arms: List[List[float]] = []
    vecs_in_arms: List[List[np.ndarray]] = []
    for L in Ls:
        autocorr_mat: np.ndarray = get_takagi_function(total_system, psi0, a_op=L, b_op=L, times=times,
                                                                old_method=old_method)
        vals, vecs = takagi(autocorr_mat, times, n=n, trim=trim)
        vals_in_arms.append(vals)
        vecs_in_arms.append(vecs)
        if plot:
            plots.plot_autocorrelation(autocorr_mat=autocorr_mat, vs=vecs, eigs=vals, times=times)
    return vals_in_arms, vecs_in_arms


def run_quantum_trajectory(quantum_system: QuantumSystem, n: int, plot=False):
    """
    Finds the quantum trajectory for each number of quanta lost to output modes for each L in the component of the
    quantum system
    :param quantum_system: The quantum system to run the method on
    :param n: The total number of lost quanta to be accounted for
    :param plot: Whether to plot the result or not
    :return: A list of lists of the results, A list for each L containing a list for each lost quantum
    """
    total_system: nw.Component = quantum_system.create_component()
    Ls = total_system.get_Ls()
    all_results = []
    for l, L in enumerate(Ls):
        Ls_other = []
        for k in range(len(Ls)):
            if l != k:
                Ls_other.append(Ls[k])
        results: List[qt.solver.Result] = quantum_trajectory_method(total_system.H,
                                                                    Ls_other,
                                                                    [L],
                                                                    quantum_system.psi0,
                                                                    quantum_system.get_expectation_observables(),
                                                                    quantum_system.times,
                                                                    n)
        all_results.append(results)
        if plot:
            for i, result in enumerate(results):
                no_of_quanta = result.expect[-1][-1]
                print(f"Prob. of {i} number of quanta is {no_of_quanta}")
            xs_list = [[quantum_system.times for _ in res.expect] for res in results]
            ys_list = [result.expect for result in results]
            pulse_options, content_options = quantum_system.get_plotting_options()
            content_options_list = [content_options for _ in results]
            subplot_options_list = [SubPlotOptions(xlabel="times", ylabel=f"content {i}") for i in range(n+1)]
            plots.simple_subplots(xs_list, ys_list, content_options_list, subplot_options_list,
                                  title='quantum trajectory')
    return all_results


def run_multiple_quantum_trajectories(quantum_system: QuantumSystem, n: int,
                                      taus: np.ndarray, tps: np.ndarray, Ts: np.ndarray):
    nT = len(quantum_system.times)
    no_of_Ls = len(quantum_system.create_component().get_Ls())

    all_no_of_quanta = [[[] for _ in range(n + 1)] for _ in range(no_of_Ls)]
    for k in range(len(taus)):
        print(f"Iteration: {k}")
        tau = taus[k]
        tp = tps[k]
        T = Ts[k]
        quantum_system.redefine_pulse_args([tp, tau])
        quantum_system.times = np.linspace(0, T, nT)

        total_system: nw.Component = quantum_system.create_component()
        Ls = total_system.get_Ls()
        all_results = []
        for l, L in enumerate(Ls):
            Ls_other = []
            for j in range(len(Ls)):
                if l != j:
                    Ls_other.append(Ls[j])
            results: List[qt.solver.Result] = quantum_trajectory_method(total_system.H,
                                                                        Ls_other,
                                                                        [L],
                                                                        quantum_system.psi0,
                                                                        quantum_system.get_expectation_observables(),
                                                                        quantum_system.times,
                                                                        n)
            all_results.append(results)
            for i, result in enumerate(results):
                no_of_quanta = result.expect[-1][-1]
                all_no_of_quanta[l][i].append(no_of_quanta)
    xs_list = [[taus for _ in range(n + 1)] for _ in all_no_of_quanta]
    ys_list = [[no_of_quantas[i] for i in range(n + 1)] for no_of_quantas in all_no_of_quanta]
    content_options_list = [[LineOptions(linetype="-", linewidth=4, color="r", label=f"prob. 0 quanta"),
                             LineOptions(linetype=":", linewidth=4, color="g", label=f"prob. 1 quanta"),
                             LineOptions(linetype="--", linewidth=4, color="b", label=f"prob. 2 quanta")]
                            for _ in all_no_of_quanta]
    subplot_options_list = [SubPlotOptions(xlabel="taus", ylabel=f"arm {i}") for i in range(len(all_no_of_quanta))]
    plots.simple_subplots(xs_list, ys_list, content_options_list, subplot_options_list,
                          title='quantum trajectory for each arm')


def run_non_hermitian_quantum_system(quantum_system: QuantumSystem, plot: bool = True,
                                     verbose: str = 'enhanced') -> qt.solver.Result:
    component: nw.Component = quantum_system.create_component()
    H: Union[qt.Qobj, qt.QobjEvo] = component.H
    Ls: List[Union[qt.Qobj, qt.QobjEvo]] = component.get_Ls()

    H_eff: Union[qt.Qobj, qt.QobjEvo] = H
    for L in Ls:
        H_eff -= 0.5j * L

    pulses = quantum_system.pulses
    psi0 = quantum_system.psi0
    times = quantum_system.times
    options = quantum_system.options
    pulse_options, content_options = quantum_system.get_plotting_options()
    e_ops: Union[List[qt.Qobj], Callable] = quantum_system.get_expectation_observables()

    component.H = H_eff
    component.L = nw.MatrixOperator(0)

    # Test plotting options
    assert len(pulse_options) == len(pulses)
    if isinstance(e_ops, Callable):
        # TODO: Implement check of length of output from function
        pass
    else:
        assert len(e_ops) == len(content_options)

    result: qt.solver.Result = calculate_expectations_and_states(component, psi0, e_ops, times, options, verbose)

    if isinstance(e_ops, Callable):
        result._expect = convert_time_dependent_e_ops_list(result, times)

    if plot:
        plots.plot_system_contents(times, pulses, pulse_options, result.expect, content_options)

    return result


def run_multiple_tau(interferometer: QuantumSystem, taus: np.ndarray, tps: np.ndarray, Ts: np.ndarray):
    """
    Gets the photon-population at each interferometer arm as a function of pulse length tau and plots the result
    :param interferometer: The interferometer to time-evolve
    :param taus: An array of the taus to evaluate the photon population of
    :param tps: A corresponding array of pulse delays, such that the gaussian pulse is contained within t = 0:T
    :param Ts: A corresponding array of max times, such that the gaussian pulse is contained within t = 0:T
    """
    psi0 = interferometer.psi0
    options = interferometer.options

    arm0_populations = []
    arm1_populations = []

    for i in range(len(taus)):
        T = Ts[i]
        tau = taus[i]
        nT = 500  # 1000                           # The number of points in time to include
        times = np.linspace(0, T, nT)  # The list of points in time to evaluate the observables
        tp = tps[i]  # 4

        interferometer.redefine_pulse_args([tp, tau])
        total_system: nw.Component = interferometer.create_component()

        L0: qt.QobjEvo = total_system.get_Ls()[0]
        L1: qt.QobjEvo = total_system.get_Ls()[1]

        def L0dagL0t(t: float, state) -> float:
            return qt.expect(L0(t).dag() * L0(t), state)

        def L1dagL1t(t: float, state) -> float:
            return qt.expect(L1(t).dag() * L1(t), state)

        e_ops = [L0dagL0t, L1dagL1t]

        result: qt.solver.Result = calculate_expectations_and_states(total_system, psi0, e_ops, times, options)
        arm0_population_t, arm1_population_t = result.expect

        arm0_population = sum(arm0_population_t) * (T / nT)  # integrate over L0dagL0
        arm1_population = sum(arm1_population_t) * (T / nT)  # integrate over L1dagL1

        arm0_populations.append(arm0_population)
        arm1_populations.append(arm1_population)

    plots.plot_arm_populations(taus, arm0_populations, arm1_populations)


def run_optimize_squeezed_states(interferometer: QuantumSystem, N: int):
    xis = np.linspace(0.1, 2, 40)
    arm0_populations = []
    arm1_populations = []
    psi0s = qt.basis(2, 0)  # Initial system state    for xi in xis:

    times = interferometer.times
    options = interferometer.options
    T = times[-1]
    nT = len(times)

    for xi in xis:
        psi0u, success_prob = get_photon_subtracted_squeezed_state(N, xi)
        psi0 = qt.tensor(psi0u, psi0s)
        input_photons = qt.expect(qt.create(N) * qt.destroy(N), psi0u)
        total_system: nw.Component = interferometer.create_component()
        L0: qt.QobjEvo = total_system.get_Ls()[0]
        L1: qt.QobjEvo = total_system.get_Ls()[1]

        def L0dagL0t(t: float, state) -> float:
            return qt.expect(L0(t).dag() * L0(t), state)

        def L1dagL1t(t: float, state) -> float:
            return qt.expect(L1(t).dag() * L1(t), state)

        e_ops = [L0dagL0t, L1dagL1t]

        result: qt.solver.Result = calculate_expectations_and_states(total_system, psi0, e_ops, times, options)
        arm0_population_t, arm1_population_t = result.expect

        arm0_population = sum(arm0_population_t) * (T / nT) / input_photons  # integrate over L0dagL0
        arm1_population = sum(arm1_population_t) * (T / nT) / input_photons * success_prob  # integrate over L1dagL1

        arm0_populations.append(arm0_population)
        arm1_populations.append(arm1_population)
    plots.plot_arm_populations(xis, arm0_populations, arm1_populations)


"""Functions for getting different kinds of states"""


def get_photon_subtracted_squeezed_state(N: int, xi: complex) -> Tuple[qt.Qobj, float]:
    """
    Gets the normalized photon subtracted squeezed state
    :param N: The size of the Hilbert space
    :param xi: The xi-parameter for the squeezed state
    :return: The photon subtracted squeezed state as a Qobj and the success probability of creating it
    """
    squeezed_state = qt.squeeze(N, xi) * qt.basis(N, 0)
    success_prob = 1 - qt.expect(qt.ket2dm(qt.basis(N, 0)), squeezed_state)
    photon_subtracted_squeezed_state = qt.destroy(N) * squeezed_state
    return photon_subtracted_squeezed_state.unit(), success_prob


def get_odd_schrodinger_cat_state(N: int, alpha: complex) -> qt.Qobj:
    """
    Generates an odd schrödinger cat state of the form given in eq. 7.116 in Gerry and Knight, Introductory Quantum
    optics
    :param N: The size of the Hilbert space
    :param alpha: The alpha coefficient for the coherent state
    :return: The Qobj for the odd cat state
    """
    odd_cat_state: qt.Qobj = (qt.coherent(N, alpha) - qt.coherent(N, -alpha)) / np.sqrt(2*(1 - np.exp(-2*alpha**2)))
    return odd_cat_state


"""Helper functions"""


def convert_time_dependent_e_ops_list(result: qt.solver.Result, times: np.ndarray) -> List[List]:
    nT = len(times)
    expect = [[0 for _ in range(nT)] for _ in range(len(result.expect[0][0]))]

    for i, t in enumerate(times):
        for j in range(len(result.expect[0][0])):
            expect[j][i] = result.expect[0][i][j]

    return expect
