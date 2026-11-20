import numpy as np

from typing import Callable, Tuple, Optional


def cumulative_trapezoid(f: np.ndarray) -> np.ndarray:
    """
    Custom trapezoidal function computing the normalized integral of f over the defined interval.

    Parameters
        f: np.ndarray: The mode function to integrate defined as a numpy array. The mode function must be
        normalized (the integration assumes a normalized mode function).

    Returns
        np.ndarray: The trapezoidal integral over f
    """
    # Extract the time from the mode function
    nt = len(f)
    tvec_unnorm = np.linspace(0, 1, nt)
    integral = np.trapezoid(f, tvec_unnorm)
    tvec_norm = tvec_unnorm / integral

    dt = np.diff(tvec_norm)

    # Custom trapezoid function starting with int(u)[0] = 1
    int = np.concatenate([
        np.zeros(1, dtype=f.dtype),
        np.cumsum(0.5 * (f[1:] + f[:-1]) * dt)
    ])

    return int


def identity_coupling(
        u: Callable[[float], complex] | np.ndarray
) -> Callable[[float], complex] | np.ndarray:
    """
    The identity coupling is the mode function itself u -> u

    Parameters
        u: Callable[[float], complex] or complex numpy array. The mode function for the coupling

    Returns
        Callable[[float], complex] of numpy array. The input mode function itself
    """
    return u


def out_coupling(
        u: Callable[[float], complex] | np.ndarray,
        uint: Optional[Callable[[float], complex]] = None
) -> Callable[[float], complex] | np.ndarray:
    """
    The time-dependent coupling coefficient necessary for releasing a pulse from a virtual cavity containing an
    input mode bound towards a downstream system.

    The coupling coefficient is defined as:
    g_out(t) = u^*(t) / sqrt(1 - int(u)_0^t)

    Parameters
        u: Callable[[float], complex] or complex numpy array. The mode function that the coupling to the virtual
        cavity should emulate.

    Returns
        Callable[[float], complex] or complex numpy array: The time-dependent coupling coefficient as an array of same
         size as input array, or as a callable in case of a callable input.
    """
    if type(u) is np.ndarray:
        uint = cumulative_trapezoid(np.conj(u) * u)
        gt = np.conj(u) / np.sqrt(1 - uint + 1e-8)
    else:
        if uint is None:
            raise ValueError("For callable u(t), uint(t) must be provided")
        gt = lambda t: np.conj(u(t)) / np.sqrt(1 - uint(t) + 1e-8)

    return gt


def in_coupling(
        u: Callable[[float], complex] | np.ndarray,
        uint: Optional[Callable[[float], complex]] = None
) -> Callable[[float], complex] | np.ndarray:
    """
    The time-dependent coupling coefficient necessary for capturing a pulse in a virtual cavity containing an
    input mode emitted from an upstream system.

    The coupling coefficient is defined as:
    g_out(t) = - u^*(t) / sqrt(int(u)_0^t)

    Parameters
        u: Callable[[float], complex] or complex numpy array. The mode function that the coupling to the virtual
        cavity should emulate.

    Returns
        Callable[[float], complex] or complex numpy array: The time-dependent coupling coefficient as an array of same
         size as input array, or as a callable in case of a callable input.
    """
    if type(u) is np.ndarray:
        uint = cumulative_trapezoid(np.conj(u) * u)
        gt = - np.conj(u) / np.sqrt(uint + 1e-8)
    else:
        if uint is None:
            raise ValueError("For callable u(t), uint(t) must be provided")
        gt = lambda t: - np.conj(u(t)) / np.sqrt(uint(t) + 1e-8)

    return gt


def aux_ip_coupling(
        u: Callable[[float], complex] | np.ndarray
) -> Callable[[float], complex] | np.ndarray:
    """
    Implements the auxiliary mode coupling in the interaction picture (the mode propagating counter to the direction
    of travel for the input mode). The coupling assumes a normalized mode function and equal input and output modes.

    The coupling coefficient is defined as:
    u(t) * cot(2 theta)

    where theta is defined as in the interaction picture transformation.

    Parameters
        u: Callable[[float], complex] or complex numpy array. The mode function that the coupling to the virtual
        cavity should emulate.

    Returns
        Callable[[float], complex] or complex numpy array: The time-dependent coupling coefficient as an array of same
        size as input array, or as a callable in case of a callable input.
    """
    gout = out_coupling(u)
    gin = in_coupling(u)

    if type(u) is np.ndarray:
        return - (gout + gin) / 2
    else:
        return lambda t: - (gout(t) + gin(t)) / 2


def ip_couplings(
        u: Callable[[float], complex] | np.ndarray
) -> Tuple[Callable[[float], complex] | np.ndarray, ...]:
    """
    Implements the rotating mode couplings in the interaction picture. The coupling assumes a normalized mode
    function and equal input and output modes.

    The coupling coefficients are defined as:
    u(t), u(t) * cot(2 theta)

    where theta is defined as in the interaction picture transformation.

    Parameters
        u: Callable[[float], complex] or complex numpy array. The mode function that the coupling to the virtual
        cavity should emulate.

    Returns
        Tuple[Callable[[float], complex] or complex numpy array]: The time-dependent coupling coefficients as arrays
        of same size as input array, or as callables in case of a callable input.
    """
    return identity_coupling(u), aux_ip_coupling(u)
