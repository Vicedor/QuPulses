"""
Adaptive integrator for the Lindblad master equation.

Solves
    drho/dt = -i [H(t), rho]
              + sum_k ( L_k(t) rho L_k(t)^dagger
                        - 1/2 { L_k(t)^dagger L_k(t), rho } )

The right-hand side is evaluated with direct matrix products (O(d^3)
per collapse operator) rather than an explicit O(d^4) superoperator,
with constant L^dagger L products precomputed.

Time stepping is delegated to scipy.integrate.solve_ivp, so any of its
methods (RK45, DOP853, LSODA, Radau, BDF, ...) can be selected through
the ``method`` argument and solver options forwarded via ``**solver_kwargs``.

Requires NumPy and SciPy.
"""

import sys
import time
import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp

__all__ = ["solve_schr_eq", "solve_master_eq", "expectation_values"]


# ----------------------------------------------------------------------------
# Right-hand side evaluation
# ----------------------------------------------------------------------------

class _SchrodingerRHS:
    """Evaluates the Schrödinger eq. right-hand side d(psi)/dt.
    """

    def __init__(self, H, on_step=None, n_eval_target=0):
        self.H = H
        self.on_step = on_step
        self.n_eval_target = n_eval_target

        # Cache constant H to skip the branch in the hot loop.
        self._H_const = None if callable(H) else H

    def __call__(self, t, psi):
        """Vector-in/vector-out signature expected by solve_ivp."""
        H = self._H_const if self._H_const is not None else self.H(t)

        # Schrödinger equation step dpsi/dt = -i H |psi>
        dpsi = -1j * H @ psi

        if self.on_step is not None:
            self.on_step(t)

        return dpsi


class _LindbladRHS:
    """Evaluates the Lindblad right-hand side d(rho)/dt.

    Precomputes L^dagger L (and caches constant operators) whenever
    possible so repeated evaluations avoid redundant work. Instances are
    read-only after construction and therefore safe to share across
    threads or processes.
    """

    def __init__(self, H, collapse_ops, on_step=None, n_eval_target=0):
        self.H = H
        self.Ls = list(collapse_ops)
        self.on_step = on_step
        self.n_eval_target = n_eval_target

        # Precompute L^dagger L for constant collapse operators.
        self._LdL_cache = [
            None if callable(L) else _dagger(L) @ L
            for L in self.Ls
        ]
        # Cache constant H to skip the branch in the hot loop.
        self._H_const = None if callable(H) else H

    def __call__(self, t, rho_flat):
        """Vector-in/vector-out signature expected by solve_ivp."""
        d = int(round(np.sqrt(rho_flat.size)))
        rho = rho_flat.reshape(d, d)

        H = self._H_const if self._H_const is not None else self.H(t)

        # Unitary part: -i (H rho - rho H)
        drho = -1j * (H @ rho - rho @ H)

        # Dissipative part, fused into one accumulate loop.
        for L, LdL in zip(self.Ls, self._LdL_cache):
            if LdL is None:                       # time-dependent operator
                L = L(t)
                LdL = _dagger(L) @ L
            Ldr = L @ rho
            drho += Ldr @ _dagger(L) - 0.5 * (LdL @ rho + rho @ LdL)

        if self.on_step is not None:
            self.on_step(t)

        return drho.ravel()


def _dagger(A):
    """Conjugate transpose."""
    return A.conj().T


class _ProgressBar:
    """Text progress bar written to stderr (carriage-return redrawn)."""

    def __init__(self, width=40, stream=sys.stderr):
        self.width = width
        self.stream = stream
        self._last_frac = -1.0
        self._t0 = time.perf_counter()
        self._started = False

    def __call__(self, t):
        frac = self._frac_of(t)
        if frac <= self._last_frac:
            return                      # only move forward
        self._last_frac = frac

        filled = int(round(self.width * frac))
        bar = "#" * filled + "-" * (self.width - filled)
        elapsed = time.perf_counter() - self._t0
        eta = elapsed / frac * (1.0 - frac) if frac > 0.02 else float("nan")

        prefix = "" if self._started else "\n"
        self._started = True
        self.stream.write(
            f"\r{prefix}[{bar}] {frac * 100:5.1f}%   "
            f"elapsed {elapsed:6.1f}s   eta {eta:6.1f}s")
        self.stream.flush()
        if frac >= 1.0:
            self.stream.write("\n")
            self.stream.flush()

    def set_times(self, t_start, t_end):
        span = t_end - t_start
        if span == 0.0:
            span = 1.0
        self._frac_of = lambda t: min(max((t - t_start) / span, 0.0), 1.0)


def _make_progress_hook(progress, t_start, t_end):
    """Turn the `progress` argument into an on_step callback or None.

    Accepted values:
      * False / None  -> no gauge
      * True          -> text progress bar on stderr
      * str           -> like True, preceded by a one-line description
      * callable      -> called as progress(t_fraction in [0, 1])
    """
    if progress is None or progress is False:
        return None
    if progress is True or isinstance(progress, str):
        bar = _ProgressBar()
        bar.set_times(t_start, t_end)
        if isinstance(progress, str) and progress:
            sys.stderr.write(f"{progress}\n")
        return bar
    if callable(progress):
        span = t_end - t_start
        if span == 0.0:
            span = 1.0

        def hook(t, _span=span, _t0=t_start, _cb=progress):
            _cb(min(max((t - _t0) / _span, 0.0), 1.0))

        return hook
    raise TypeError(
        "progress must be bool, str, callable, or None; got "
        f"{type(progress).__name__}")


def solve_schr_eq(psi0, H, times,
                    method="RK45", rtol=1e-6, atol=1e-9,
                    renormalize=False, progress=False, **solver_kwargs):
    """Integrate the Lindblad master equation and sample rho at given times.

    Parameters
    ----------
    psi0 : (d,) array_like
        Initial state vector, taken to be the state at the earliest
        requested time (i.e. at ``min(times)``).
    H : (d, d) array_like or Callable[float -> (d, d) ndarray]
        Hamiltonian. If callable, evaluated as H(t) at each solver step.
    times : (M,) array_like
        Times at which the state is sampled. The integration runs from
        ``min(times)`` to ``max(times)``; any order is accepted and the
        output follows the order of `times`.
    method : str, optional
        Any method supported by ``scipy.integrate.solve_ivp``:
        'RK45' (default), 'RK23', 'DOP853', 'Radau', 'BDF', 'LSODA'.
        'DOP853' is a good upgrade for high-accuracy needs; 'LSODA',
        'Radau', or 'BDF' are worth trying for stiff systems.
    rtol, atol : float, optional
        Relative and absolute error tolerances passed to the solver.
    renormalize : bool, optional
        If True, rescale each stored rho to unit trace at the sample
        times. (Per-step renormalization is not possible with solve_ivp;
        trace drift over an integration is normally well below the local
        error tolerance.)
    progress : bool, str, or callable, optional
        Progress gauge for the integration.
          * False or None (default): no gauge.
          * True: text progress bar (percent, elapsed time, ETA) written
            to stderr, so stdout stays clean.
          * str: like True, with the string shown as a label line.
          * callable: invoked as ``progress(fraction)`` with fraction in
            [0, 1] tracked through the solver's position in time.
        Note the gauge updates on right-hand-side evaluations, so it is
        slightly conservative (it never overshoots the true position).
    **solver_kwargs
        Additional keyword arguments forwarded to ``solve_ivp`` (e.g.
        ``max_step``, ``first_step``, ``jac_sparsity``).

    Returns
    -------
    rhos : (M, d, d) ndarray
        Density matrices at the requested times (same order as `times`).
    """
    psi0 = np.asarray(psi0, dtype=complex)
    if psi0.ndim != 1:
        raise ValueError("psi0 must be a (d,) vector.")
    dim = psi0.shape[0]

    times = np.asarray(times, dtype=float).ravel()
    if times.size == 0:
        return np.empty((0, dim), dtype=complex)

    H0 = H(times.min()) if callable(H) else H
    if H0.shape != (dim, dim):
        raise ValueError(
            f"Hamiltonian has shape {H0.shape}, "
            f"expected {(dim, dim)}.")

    # Integration runs between the extreme requested times.
    t_start, t_end = float(times.min()), float(times.max())

    on_step = _make_progress_hook(progress, t_start, t_end)
    rhs = _SchrodingerRHS(H, on_step=on_step)

    # Sample times must be sorted for solve_ivp's t_eval; remember the
    # permutation so the output follows the caller's order.
    order = np.argsort(times, kind="stable")
    t_sorted = times[order]

    if t_start == t_end:
        # Single unique time: no integration needed.
        results = np.broadcast_to(psi0, (times.size, dim)).copy()
        if renormalize:
            norm = np.inner(psi0, psi0)
            results = results / norm
        if on_step is not None:
            on_step(t_end)          # report completion
        return results

    sol = solve_ivp(
        rhs,
        (t_start, t_end),
        psi0,
        method=method,
        t_eval=t_sorted,
        rtol=rtol,
        atol=atol,
        **solver_kwargs,
    )
    if not sol.success:
        raise RuntimeError(
            f"solve_ivp failed: {sol.message}")

    results = sol.y.T.reshape(t_sorted.size, dim)

    if renormalize:
        norm = np.einsum('ij, ij -> i', results, results.conj())
        norm = np.where(np.abs(norm) > 0, norm, 1.0)
        results = results / norm[:, None].real

    # Restore the caller's ordering of `times`.
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(order.size)
    return results[inv_order]


def solve_master_eq(rho0, H, collapse_ops, times,
                    method="RK45", rtol=1e-6, atol=1e-9,
                    renormalize=False, progress=False, **solver_kwargs):
    """Integrate the Lindblad master equation and sample rho at given times.

    Parameters
    ----------
    rho0 : (d, d) array_like
        Initial density matrix or state vector, taken to be the state at the earliest
        requested time (i.e. at ``min(times)``). State vector is converted to density
        matrix.
    H : (d, d) array_like or Callable[float -> (d, d) ndarray]
        Hamiltonian. If callable, evaluated as H(t) at each solver step.
    collapse_ops : list
        Collapse operators L_k. Each element is either a (d, d) array or
        a callable with the same signature as H (t -> operator).
    times : (M,) array_like
        Times at which the state is sampled. The integration runs from
        ``min(times)`` to ``max(times)``; any order is accepted and the
        output follows the order of `times`.
    method : str, optional
        Any method supported by ``scipy.integrate.solve_ivp``:
        'RK45' (default), 'RK23', 'DOP853', 'Radau', 'BDF', 'LSODA'.
        'DOP853' is a good upgrade for high-accuracy needs; 'LSODA',
        'Radau', or 'BDF' are worth trying for stiff systems.
    rtol, atol : float, optional
        Relative and absolute error tolerances passed to the solver.
    renormalize : bool, optional
        If True, rescale each stored rho to unit trace at the sample
        times. (Per-step renormalization is not possible with solve_ivp;
        trace drift over an integration is normally well below the local
        error tolerance.)
    progress : bool, str, or callable, optional
        Progress gauge for the integration.
          * False or None (default): no gauge.
          * True: text progress bar (percent, elapsed time, ETA) written
            to stderr, so stdout stays clean.
          * str: like True, with the string shown as a label line.
          * callable: invoked as ``progress(fraction)`` with fraction in
            [0, 1] tracked through the solver's position in time.
        Note the gauge updates on right-hand-side evaluations, so it is
        slightly conservative (it never overshoots the true position).
    **solver_kwargs
        Additional keyword arguments forwarded to ``solve_ivp`` (e.g.
        ``max_step``, ``first_step``, ``jac_sparsity``).

    Returns
    -------
    rhos : (M, d, d) ndarray
        Density matrices at the requested times (same order as `times`).
    """
    if len(collapse_ops) == 0 and rho0.ndim == 1:
        # Solve Schrödinger equation instead with state vector
        return solve_schr_eq(psi0=rho0, H=H, times=times, method=method, rtol=rtol, atol=atol,
                    renormalize=renormalize, progress=progress, **solver_kwargs)

    rho0 = np.asarray(rho0, dtype=complex)
    if rho0.ndim == 1:
        rho0 = np.outer(rho0, _dagger(rho0))
    if rho0.ndim != 2 or rho0.shape[0] != rho0.shape[1]:
        raise ValueError("rho0 must be a square (d, d) matrix.")
    dim = rho0.shape[0]

    times = np.asarray(times, dtype=float).ravel()
    if times.size == 0:
        return np.empty((0, dim, dim), dtype=complex)

    collapse_ops = list(collapse_ops) if collapse_ops is not None else []
    for k, L in enumerate(collapse_ops):
        op = L(times.min()) if callable(L) else L
        if op.shape != (dim, dim):
            raise ValueError(
                f"Collapse operator {k} has shape {op.shape}, "
                f"expected {(dim, dim)}.")

    H0 = H(times.min()) if callable(H) else H
    if H0.shape != (dim, dim):
        raise ValueError(
            f"Hamiltonian has shape {H0.shape}, "
            f"expected {(dim, dim)}.")

    # Integration runs between the extreme requested times.
    t_start, t_end = float(times.min()), float(times.max())

    on_step = _make_progress_hook(progress, t_start, t_end)
    rhs = _LindbladRHS(H, collapse_ops, on_step=on_step)

    # Sample times must be sorted for solve_ivp's t_eval; remember the
    # permutation so the output follows the caller's order.
    order = np.argsort(times, kind="stable")
    t_sorted = times[order]

    if t_start == t_end:
        # Single unique time: no integration needed.
        results = np.broadcast_to(rho0, (times.size, dim, dim)).copy()
        if renormalize:
            tr = np.trace(results, axis1=1, axis2=2)
            tr = np.where(np.abs(tr) > 0, tr, 1.0)
            results = results / tr[:, None, None].real
        if on_step is not None:
            on_step(t_end)          # report completion
        return results

    sol = solve_ivp(
        rhs,
        (t_start, t_end),
        rho0.ravel(),
        method=method,
        t_eval=t_sorted,
        rtol=rtol,
        atol=atol,
        **solver_kwargs,
    )
    if not sol.success:
        raise RuntimeError(
            f"solve_ivp failed: {sol.message}")

    results = sol.y.T.reshape(t_sorted.size, dim, dim)

    if renormalize:
        tr = np.trace(results, axis1=1, axis2=2)
        tr = np.where(np.abs(tr) > 0, tr, 1.0)
        results = results / tr[:, None, None].real

    # Restore the caller's ordering of `times`.
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(order.size)
    return results[inv_order]


def expectation_values(states, times, observables, assume_hermitian=False):
    """Compute expectation values <O(t)> = Tr[rho(t) O(t)] at sample times.

    Parameters
    ----------
    states : Array of state vectors or density matrices for each time step in times
        If state vector: (M, d) array_like, where M is the time axis
        If density matrix: (M, d, d) array_like, where M is the time axis.
        This is the direct output of :func:`solve_master_eq` for a single trajectory.
    times : (M,) array_like
        The times corresponding to the time axis of `states`. Only their
        ordering matters: element ``m`` of the time axis is matched with
        ``times[m]``.
    observables : list
        Operators O to measure. Each element is either a sparse or dense (d, d) array
        (constant observable) or a callable ``t -> sparse or dense (d, d) array``.
    assume_hermitian : bool, optional
        If True, the imaginary part of every expectation value is
        discarded and a real array is returned.

    Returns
    -------
    values : (..., M, K) ndarray
        ``values[..., m, k]`` is expectation value <O_k(t_m)>. Complex, unless
        ``assume_hermitian=True``.
    """
    states = np.asarray(states, dtype=complex)
    vector = False
    if states.ndim == 2:
        vector = True
    elif states.ndim != 3 or states.shape[-1] != states.shape[-2]:
        raise ValueError(
            "states must have shape (M, d) or (M, d, d) with a time axis M, got "
            f"{states.shape}.")

    times = np.asarray(times, dtype=float).ravel()
    if times.size != states.shape[0]:
        raise ValueError(
            f"times has {times.size} entries but states has "
            f"{states.shape[0]} along its time axis; they must match.")
    dim = states.shape[-1]

    observables = list(observables) if observables is not None else []

    values = np.empty((times.size, len(observables)), dtype=complex)

    for k, obs in enumerate(observables):
        if callable(obs):
            # Evaluate the observable at each sample time, then batch
            # the traces in a single einsum over the (M, d, d) stack.
            for m, t in enumerate(times):
                o = obs(t)
                if type(o) is np.ndarray or sp.issparse(o):
                    if o.shape != (dim, dim):
                        raise ValueError(
                            f"Observable {k} returned shape {o.shape} at t={t}, "
                            f"expected {(dim, dim)}.")
                else:
                    raise ValueError(
                        f'Observable {k} returned not an ndarray or sparse array, but type {type(o)}')
                if vector:
                    values[m, k] = states[m].conj().T @ o @ states[m]
                else:
                    values[m, k] = (states[m] @ o).trace()
        else:
            o = obs
            if type(o) is np.ndarray or sp.issparse(o):
                if o.shape != (dim, dim):
                    raise ValueError(
                        f"Observable {k} has shape {o.shape}, "
                        f"expected {(dim, dim)}.")
            else:
                raise ValueError(
                    f'Observable {k} returned not an ndarray or sparse array, but type {type(o)}')
            for m, _ in enumerate(times):
                if vector:
                    values[m, k] = states[m].conj().T @ o @ states[m]
                else:
                    values[m, k] = (states[m] @ o).trace()

    if assume_hermitian:
        return values.real
    return values
