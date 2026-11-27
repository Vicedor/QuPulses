"""
basis.py - Numerical representation of N emitters with individually scalable dimensions sharing M excitations in total.
Numerical representation of spin chain truncated to a maximum number of excitations.

Includes the option to describe an additional bosonic field with many modes coupled to the spin chain

Sparse support: every operator constructor accepts ``sparse=False`` (default).
With ``sparse=True`` the operators are returned as scipy.sparse.csr_matrix
objects built directly from their nonzero elements, which is essential when
the number of modes is large (e.g. 3D k-space discretizations). The dense
implementation is unchanged and remains the default.
"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse import csr_matrix, kron
from typing import Dict, List, Tuple, Sequence, Optional
import functools
import time


def main():
    excitations = [1, 2, 3]
    max_excitations = 3

    basis, index = truncated_basis(excitations, max_excitations)
    ops = create_truncated_operators(excitations, max_excitations)
    ops_sparse = create_truncated_operators(excitations, max_excitations, sparse=True)
    ops_sparse2 = create_truncated_operators2(excitations, max_excitations, sparse=True)

    for i in range(len(ops_sparse)):
        assert np.allclose(ops_sparse[i].toarray(), ops_sparse2[i].toarray())

    full_dim = int(np.prod([e + 1 for e in excitations]))

    print("Per-site cutoffs      :", excitations)
    print("Total excitations     :", max_excitations)
    print("Full space dimension  :", full_dim)
    print("Truncated dimension   :", len(basis))

    print("\nTruncated basis states:")
    for k, state in enumerate(basis):
        print(f"  |{k}> = {state}   (total = {sum(state)})")

    for i, op in enumerate(ops):
        print(f"\na_{i} =\n{np.round(op, 6)}")

    # ------------------------------------------------------------------
    # Verification: the truncated operator must equal the full-space
    # operator with rows and columns restricted to the retained states.
    # ------------------------------------------------------------------
    print("\nVerification against projection of the full operators:")
    full_ops = create_operators(excitations)
    idx = [full_space_index(state, excitations) for state in basis]

    for i, (op, full_op) in enumerate(zip(ops, full_ops)):
        projected = full_op.toarray()[np.ix_(idx, idx)]
        ok = np.allclose(op, projected)
        print(f"  site {i}: {'OK' if ok else 'MISMATCH'}")
        assert ok, f"truncated operator for site {i} disagrees with projection"

    # Sanity check on a known action: a_0 acting on the state with one
    # excitation in site 0 returns the vacuum with amplitude sqrt(1).
    vacuum = basis.index(tuple([0] * len(excitations)))
    one_in_site_0 = basis.index(tuple([1] + [0] * (len(excitations) - 1)))
    assert np.isclose(ops[0][vacuum, one_in_site_0], 1.0)
    print("  a_0 |1,0,0> = |0,0,0> : OK")

    # ------------------------------------------------------------------
    # Verification: sparse operators must agree with the dense ones.
    # ------------------------------------------------------------------
    print("\nVerification of sparse operators against dense operators:")
    for i, (op, op_s) in enumerate(zip(ops, ops_sparse)):
        assert sp.issparse(op_s), "sparse flag did not produce a sparse operator"
        ok = np.allclose(op, op_s.toarray())
        print(f"  site {i}: {'OK' if ok else 'MISMATCH'}")
        assert ok, f"sparse operator for site {i} disagrees with dense operator"

    dense_from_sparse = get_creation_operators(ops_sparse)
    dense_creation_ref = get_creation_operators(ops)
    for i, (op_dag, op_dag_ref) in enumerate(zip(dense_from_sparse, dense_creation_ref)):
        assert np.allclose(op_dag.toarray(), op_dag_ref), \
            f"sparse creation operator for site {i} disagrees with dense"
    print("  creation operators (via get_creation_operators): OK")

    """Demo the emitter + mode operators."""
    N = 2  # two-level emitters
    K = 1  # bosonic mode
    M = 2  # max total excitations

    print(f"Setup: N={N} emitters, K={K} mode(s), M={M} max excitations\n")

    sigma_ops, mode_ops = create_emitter_mode_operators(N, K, M)
    dim = (sigma_ops if sigma_ops is not None else mode_ops)[0].shape[0]

    print(f"Basis states ({dim} total):")
    for k, state in enumerate(basis):
        em_config = state[:N]
        mode_config = state[N:]
        print(f"  |{k}> = |em:{em_config}, mode:{mode_config}>")

    print("\nEmitter lowering operators (sigma^-):")
    for i, op in enumerate(sigma_ops):
        print(f"\nsigma_minus_{i} =\n{np.round(op, 3)}")

    print("\nMode annihilation operators (a):")
    for k, op in enumerate(mode_ops):
        print(f"\na_{k} =\n{np.round(op, 3)}")

    # Demonstrate a transition: a_0 applied to the one-photon state
    # |em:(0,0), mode:(1)> should return the vacuum with amplitude 1.
    one_photon = tuple([0] * N + [1])
    vacuum = tuple([0] * (N + K))
    row = basis.index(vacuum)
    col = basis.index(one_photon)
    amp = mode_ops[0][row, col]
    print("\nCheck: a_0 |0,0;1> =", amp, "-> vacuum (expect 1.0)")
    assert np.isclose(amp, 1.0)

    # Demonstrate sigma^- applied to a state with emitter 0 excited
    raised = tuple([1] + [0] * (N + K - 1))
    col = basis.index(raised)
    amp = sigma_ops[0][row, col]
    print("Check: sigma^-_0 |e,g;0> =", amp, "-> vacuum (expect 1.0)")
    assert np.isclose(amp, 1.0)

    # Same demo in sparse form, verifying agreement with the dense result.
    sigma_ops_s, mode_ops_s = create_emitter_mode_operators(N, K, M, sparse=True)
    dim_s = (sigma_ops_s if sigma_ops_s is not None else mode_ops_s)[0].shape[0]
    assert dim_s == dim
    for op, op_s in list(zip(sigma_ops, sigma_ops_s)) + list(zip(mode_ops, mode_ops_s)):
        assert np.allclose(op, op_s.toarray()), \
            "sparse emitter/mode operator disagrees with dense operator"
    print("Sparse emitter/mode demo: OK")


def create_initial_state(
    excitations: List[int],
    max_excitations: int,
    occupations: Sequence[int],
    basis: Optional[List[Tuple[int, ...]]] = None,
    index: Optional[Dict[Tuple[int, ...], int]] = None,
) -> np.ndarray:
    """
    Create an initial state vector in the truncated basis.

    The user specifies the occupation of every site: a 0 for a site in the
    ground state and a positive integer n for a site holding n excitations
    (1 for an excited two-level emitter, or an arbitrary photon number for a
    bosonic mode). The function locates the matching basis state returned by
    truncated_basis and builds the corresponding unit state vector.

    The returned vector is a plain 1-D numpy array of length dim. This is
    memory-cheap even for very large spaces (one complex number per basis
    state), so no sparse variant is needed here.

    Args:
        excitations: List of the maximum excitations of each site
        max_excitations: Maximum number of excitations in total
        occupations: Desired occupation numbers, one entry per site. Site
                     ordering matches the excitations list.
        basis: List of the basis states, output of truncated_basis.
        index: Dictionary mapping (site, occupation) to site index,
                   output of truncated_basis.

    Returns:
        State vector of length dim (the truncated Hilbert space dimension),
        with a 1 in the component corresponding to the requested occupation
        tuple and 0 elsewhere.

    Raises:
        ValueError: If the requested state is not contained in the truncated
                    space, i.e. if some site exceeds its local cutoff or the
                    total occupation exceeds max_excitations. The error
                    message spells out which condition was violated, so you
                    can immediately see whether to raise the local cutoff or
                    the global budget M.
    """
    occ = tuple(int(n) for n in occupations)

    if len(occ) != len(excitations):
        raise ValueError(
            f"occupations has {len(occ)} entries but there are "
            f"{len(excitations)} sites"
        )

    # Check local cutoffs
    for site, (n, cutoff) in enumerate(zip(occ, excitations)):
        if n < 0:
            raise ValueError(f"Occupation numbers must be non-negative, "
                             f"got {n} at site {site}")
        if n > cutoff:
            raise ValueError(
                f"Site {site} requests {n} excitations but its local "
                f"cutoff is {cutoff}"
            )

    # Check global budget
    total = sum(occ)
    if total > max_excitations:
        raise ValueError(
            f"Requested state {occ} has {total} total excitations, which "
            f"exceeds the truncation budget max_excitations = "
            f"{max_excitations}. Increase max_excitations or choose a state "
            f"with fewer excitations."
        )

    # The state is admissible: locate it in the truncated basis
    if basis is None:
        basis, index = truncated_basis(excitations, max_excitations)

    psi = np.zeros(len(basis), dtype=complex)
    psi[index[occ]] = 1.0
    return psi


def create_emitter_mode_initial_state(
    N: int,
    K: int,
    M: int,
    emitter_excited: Sequence[int],
    mode_photons: Sequence[int],
    basis: Optional[List[Tuple[int, ...]]] = None,
    index: Optional[Dict[Tuple[int, ...], int]] = None,
) -> np.ndarray:
    """
    Initial state for the emitter+mode system, with a user-friendly interface.

    Instead of passing the raw occupations list, the user states which
    emitters are excited and how many photons each mode holds.

    Args:
        N: Number of two-level emitters
        K: Number of bosonic field modes
        M: Maximum total number of excitations (shared budget)
        emitter_excited: Iterable of the indices of the emitters that start
                         in the excited state. All others start in |g>.
                         Indices run from 0 to N-1.
        mode_photons: Photon number for each mode, one entry of size K
                      (entry k is the initial occupation of mode k).
        basis: List of the basis states, output of truncated_basis.
        index: Dictionary mapping (site, occupation) to site index,
                   output of truncated_basis.

    Returns:
        State vector of length dim in the truncated basis (same ordering as
        truncated_basis with excitations = [1]*N + [M]*K).

    Raises:
        ValueError: For invalid emitter indices, wrong-length mode_photons,
                    or if the requested state violates local/global cutoffs.
    """
    if N < 0 or K < 0 or M < 0:
        raise ValueError("N, K and M must be non-negative")

    if len(mode_photons) != K:
        raise ValueError(f"mode_photons must have {K} entries, "
                         f"got {len(mode_photons)}")

    emitter_occ = [0] * N
    for i in emitter_excited:
        if not (0 <= i < N):
            raise ValueError(f"Emitter index {i} is out of range for "
                             f"N = {N} emitters")
        if emitter_occ[i] == 1:
            raise ValueError(f"Emitter {i} listed twice in emitter_excited")
        emitter_occ[i] = 1

    occupations = emitter_occ + [int(n) for n in mode_photons]
    excitations = [1] * N + [M] * K

    return create_initial_state(excitations, M, occupations, basis=basis, index=index)


def identity(max_excitations: int, sparse: bool = False):
    """dim x dim identity, dense numpy array by default, sparse CSR if requested."""
    dim = max_excitations + 1
    if sparse:
        return sp.identity(dim, dtype=complex, format="csr")
    return np.eye(dim, dtype=complex)


def destroy(max_excitations: int = 1, sparse: bool = False):
    """Annihilation operator for a bosonic field mode."""
    # Single-mode annihilation in Fock basis |0>, |1>, ..., |n_max>
    dim = max_excitations + 1
    if sparse:
        data = np.sqrt(np.arange(1, dim, dtype=float))
        row = np.arange(dim - 1)
        return csr_matrix((data, (row, row + 1)),
                          shape=(dim, dim), dtype=complex)
    return np.diag(np.sqrt(np.arange(1, dim)), k=1)


def create_operators(excitations: List[int]) -> List[csr_matrix]:
    """
    Create array of annihilation operators for all modes.

    Each operator acts on the full emitter Hilbert space, but as a sparse matrix.

    Args:
        excitations: List of the maximum excitations of each site

    Returns:
        annihilation_arr[i]: annihilation operator for site i
    """
    num_ops = len(excitations)

    ops_arr = []

    for i in range(num_ops):
        ops = [csr_matrix(identity(excitations[j])) for j in range(num_ops)]
        ops[i] = csr_matrix(destroy(excitations[i]))

        ops_arr.append(functools.reduce(lambda a, b: kron(a, b), ops))

    return ops_arr


def truncated_basis(excitations: List[int],
                    max_excitations: int) -> Tuple[List[Tuple[int, ...]], Dict[Tuple[int, ...], int]]:
    """
    Enumerate the basis states of the truncated Hilbert space.

    A basis state is a tuple (n_0, n_1, ..., n_{N-1}) of occupation numbers
    satisfying

        0 <= n_i <= excitations[i]        for every site i
        sum_i n_i <= max_excitations      at most maximum excitations across whole chain

    The states are returned sorted by total excitation number and then
    lexicographically, so the ground state is first and each fixed-total-
    excitation manifold occupies a contiguous block of indices. That block
    structure is convenient later when assembling or block-diagonalising a
    Hamiltonian.

    Iterative (explicit-stack) implementation of the same depth-first walk,
    so it does not hit Python's recursion limit for large numbers of sites.

    Args:
        excitations: List of the maximum excitations of each site
        max_excitations: Maximum number of excitations in total

    Returns:
        List of occupation-number tuples, one per basis state
        Dict of state-tuple to index in basis
    """
    num_sites = len(excitations)
    if num_sites == 0:
        return [()]
    if max_excitations < 0:
        raise ValueError("max_excitations must be non-negative")
    if any(e < 1 for e in excitations):
        raise ValueError("every entry of excitations must be greater than zero")

    M = int(max_excitations)
    caps = np.asarray(excitations, dtype=np.int64)

    # ---- counting DP: C[j][q] = ways to fill sites j..N-1 with total <= q --
    C = np.zeros((num_sites + 1, M + 1), dtype=np.int64)
    C[num_sites, :] = 1
    q = np.arange(M + 1)
    for j in range(num_sites - 1, -1, -1):
        cap = int(caps[j])
        S = np.cumsum(C[j + 1])
        Cj = S.copy()
        cut = q - cap - 1
        mask = cut >= 0
        Cj[mask] -= S[cut[mask]]
        C[j] = Cj

    dim_lex = int(C[0, M])
    dtype = np.int16 if M < 32768 else np.int64
    A = np.zeros((dim_lex, num_sites), dtype=dtype)

    Rs = np.full(1, M, dtype=np.int64)

    for j in range(num_sites):
        cap = int(caps[j])
        L = np.minimum(cap, Rs) + 1                # children per block

        child_R = Rs.repeat(L)
        n_children = int(L.sum())
        block_offsets = np.concatenate(([0], np.cumsum(L)[:-1]))
        child_n = np.arange(n_children) - block_offsets.repeat(L)

        sizes = C[j + 1][child_R - child_n]        # rows owned by each child

        A[:, j] = np.repeat(child_n, sizes)
        Rs = child_R - child_n

    # ---- validation --------------------------------------------------------
    assert np.all((A >= 0) & (A <= caps[None, :])), \
        "truncated_basis: out-of-range occupation entries"
    totals = A.sum(axis=1, dtype=np.int64)
    order = np.argsort(totals, kind="stable")
    A = A[order]

    states = list(map(tuple, A.tolist()))
    assert len(set(states)) == len(states), \
        "truncated_basis: duplicate states -- row coverage was incomplete"

    index: Dict[Tuple[int, ...], int] = {state: k for k, state in enumerate(states)}
    return states, index

def emitter_mode_basis(
    N: int,
    K: int,
    M: int,
) -> Tuple[List[Tuple[int, ...]], Dict[Tuple[int, ...], int]]:
    """
    Enumerate the basis states of the truncated Hilbert space of
    N emitters and M bosonic modes sharing M excitations.

    A basis state is a tuple (n_0, n_1, ..., n_{N-1}) of occupation numbers
    satisfying

        0 <= n_i <= excitations[i]        for every site i
        sum_i n_i <= max_excitations      at most maximum excitations across whole chain

    The states are returned sorted by total excitation number and then
    lexicographically, so the ground state is first and each fixed-total-
    excitation manifold occupies a contiguous block of indices. That block
    structure is convenient later when assembling or block-diagonalising a
    Hamiltonian.

    Iterative (explicit-stack) implementation of the same depth-first walk,
    so it does not hit Python's recursion limit for large numbers of sites.

    Args:
        N: Number of two-level emitters
        K: Number of bosonic modes
        M: Total number of excitations they share between them

    Returns:
        List of occupation-number tuples, one per basis state
        Dict of state-tuple to index in basis
    """
    excitations = [1] * N + [M] * K
    return truncated_basis(excitations, M)


def full_space_index(state: Tuple[int, ...], excitations: List[int]) -> int:
    """
    Map an occupation-number tuple to its index in the untruncated space.

    Uses the same Kronecker ordering as create_operators: site 0 is the most
    significant factor, so
        index = ((n_0 * d_1 + n_1) * d_2 + n_2) * ... ,  d_i = excitations[i] + 1

    Args:
        state: Occupation numbers, one per site
        excitations: List of the maximum excitations of each site

    Returns:
        Row/column index of the state in the full (untruncated) space
    """
    index = 0
    for n, cutoff in zip(state, excitations):
        index = index * (cutoff + 1) + n
    return index


def create_truncated_operators(excitations: List[int],
                               max_excitations: int,
                               sparse: bool = False,
                               basis: Optional[List[Tuple[int, ...]]] = None,
                               index: Optional[Dict[Tuple[int, ...], int]] = None,
                               ):
    """
    Create array of annihilation operators for all modes.

    Each operator acts on the truncated Hilbert space. The Hilbert space is
    truncated to a maximum number of excitations.

    The basis ordering is exactly the one returned by
    truncated_basis(excitations, max_excitations), so the returned matrices can
    be combined directly with vectors expressed in that basis.

    Matrix elements are
        <m| a_i |n> = sqrt(n_i)   if m = n - e_i,
                     = 0          otherwise,
    where e_i is the unit vector in direction i.

    Note that no information is lost by truncating an annihilation operator:
    removing an excitation can only lower the total occupation, so a_i maps the
    truncated space into itself. (Creation operators, by contrast, would map
    states at the top of the budget out of the space and would need care.)

    With ``sparse=True`` each operator is built directly as a CSR matrix from
    its nonzero matrix elements; nothing is ever densified, so this is the
    route to use when the number of sites (emitters + modes) is large. The
    number of nonzeros per operator never exceeds the number of basis states.

    Args:
        excitations: List of the maximum excitations of each site
        max_excitations: Maximum number of excitations in total
        sparse: If True, return scipy.sparse.csr_matrix operators in a list;
                if False (default), return a dense numpy array of shape
                (num_sites, dim, dim) as before.
        basis: List of the basis states, output of truncated_basis.
        index: Dictionary mapping (site, occupation) to site index,
               output of truncated_basis.

    Returns:
        Dense: numpy array of dimension (N, dim, dim) with annihilation
               operators for site i, as first axis N, and (dim, dim) is size
               of each operator.
        Sparse: list of N scipy.sparse.csr_matrix operators of shape
                (dim, dim). A list is used because sparse matrices cannot be
                stacked in a single numpy array; ordinary Python slicing
                (e.g. ops[:N]) still works.
    """
    if len(excitations) == 0:
        raise ValueError("excitations must contain at least one site")
    if max_excitations < 0:
        raise ValueError("max_excitations must be non-negative")
    if any(e < 1 for e in excitations):
        raise ValueError("every entry of excitations must be greater than zero")

    x0 = time.time()
    if basis is None:
        basis, index = truncated_basis(excitations, max_excitations)
    x1 = time.time()

    dim = len(basis)
    num_sites = len(excitations)

    if sparse:
        ops_list: List[csr_matrix] = []
        x2 = time.time()
        for i in range(num_sites):  # 14 seconds
            rows: List[int] = []
            cols: List[int] = []
            data: List[float] = []
            for col, state in enumerate(basis):
                n_i = state[i]
                if n_i == 0:
                    continue  # a_i |...> = 0, column stays empty

                lowered = list(state)
                lowered[i] -= 1
                # Guaranteed to be in the basis: total occupation decreased by one and the local cutoff is still satisfied.
                rows.append(index[tuple(lowered)])
                cols.append(col)
                data.append(np.sqrt(n_i))

            ops_list.append(
                csr_matrix((data, (rows, cols)),
                           shape=(dim, dim), dtype=complex)
            )
        x3 = time.time()
        print('x1 - x0:', x1 - x0)
        print('x2 - x1:', x2 - x1)
        print('x3 - x2:', x3 - x2)

        return ops_list

    annihilation_arr: np.ndarray = np.empty((num_sites, dim, dim), dtype=complex)

    for i in range(num_sites):
        op = np.zeros((dim, dim), dtype=complex)

        for col, state in enumerate(basis):
            n_i = state[i]
            if n_i == 0:
                continue  # a_i |...> = 0, column stays empty

            lowered = list(state)
            lowered[i] -= 1
            # Guaranteed to be in the basis: total occupation decreased by one and the local cutoff is still satisfied.
            row = index[tuple(lowered)]
            op[row, col] = np.sqrt(n_i)

        annihilation_arr[i, :, :] = op

    return annihilation_arr


def create_truncated_operators2(excitations: List[int],
                               max_excitations: int,
                               sparse: bool = False,
                               basis: Optional[List[Tuple[int, ...]]] = None,
                               index: Optional[Dict[Tuple[int, ...], int]] = None,
                               ):
    """
    Create array of annihilation operators for all modes.

    Each operator acts on the truncated Hilbert space. The Hilbert space is
    truncated to a maximum number of excitations.

    The basis ordering is exactly the one returned by
    truncated_basis(excitations, max_excitations), so the returned matrices can
    be combined directly with vectors expressed in that basis.

    Matrix elements are
        <m| a_i |n> = sqrt(n_i)   if m = n - e_i,
                     = 0          otherwise,
    where e_i is the unit vector in direction i.

    Note that no information is lost by truncating an annihilation operator:
    removing an excitation can only lower the total occupation, so a_i maps the
    truncated space into itself. (Creation operators, by contrast, would map
    states at the top of the budget out of the space and would need care.)

    With ``sparse=True`` each operator is built directly as a CSR matrix from
    its nonzero matrix elements; nothing is ever densified, so this is the
    route to use when the number of sites (emitters + modes) is large. The
    number of nonzeros per operator never exceeds the number of basis states.

    Args:
        excitations: List of the maximum excitations of each site
        max_excitations: Maximum number of excitations in total
        sparse: If True, return scipy.sparse.csr_matrix operators in a list;
                if False (default), return a dense numpy array of shape
                (num_sites, dim, dim) as before.
        basis: List of the basis states, output of truncated_basis.
        index: Dictionary mapping (site, occupation) to site index,
               output of truncated_basis.

    Returns:
        Dense: numpy array of dimension (N, dim, dim) with annihilation
               operators for site i, as first axis N, and (dim, dim) is size
               of each operator.
        Sparse: list of N scipy.sparse.csr_matrix operators of shape
                (dim, dim). A list is used because sparse matrices cannot be
                stacked in a single numpy array; ordinary Python slicing
                (e.g. ops[:N]) still works.
    """
    if len(excitations) == 0:
        raise ValueError("excitations must contain at least one site")
    if max_excitations < 0:
        raise ValueError("max_excitations must be non-negative")
    if any(e < 1 for e in excitations):
        raise ValueError("every entry of excitations must be greater than zero")

    x0 = time.time()
    if basis is None:
        basis, index = truncated_basis(excitations, max_excitations)
    x1 = time.time()

    basis2 = np.asarray(basis)
    dim = len(basis)
    num_sites = len(excitations)

    if sparse:
        ops_list: List[csr_matrix] = []
        x2 = time.time()
        for i in range(num_sites):  # 14 seconds
            cols: List[int] = list(np.ravel(np.argwhere(basis2[:, i] != 0)))
            basis3 = basis2[cols, :].copy()
            basis3[:, i] -= 1
            rows = list(map(index.get, [tuple(basis3[i]) for i in range(basis3.shape[0])]))
            data = list(np.sqrt(basis2[cols, i]))
            ops_list.append(
                csr_matrix((data, (rows, cols)),
                           shape=(dim, dim), dtype=complex)
            )
        x3 = time.time()
        print('x1 - x0:', x1 - x0)
        print('x2 - x1:', x2 - x1)
        print('x3 - x2:', x3 - x2)

        return ops_list

    annihilation_arr: np.ndarray = np.empty((num_sites, dim, dim), dtype=complex)

    for i in range(num_sites):
        op = np.zeros((dim, dim), dtype=complex)

        for col, state in enumerate(basis):
            n_i = state[i]
            if n_i == 0:
                continue  # a_i |...> = 0, column stays empty

            lowered = list(state)
            lowered[i] -= 1
            # Guaranteed to be in the basis: total occupation decreased by one and the local cutoff is still satisfied.
            row = index[tuple(lowered)]
            op[row, col] = np.sqrt(n_i)

        annihilation_arr[i, :, :] = op

    return annihilation_arr


def create_emitter_mode_operators(
    N: int,
    K: int,
    M: int,
    sparse: bool = False,
    basis: Optional[List[Tuple[int, ...]]] = None,
    index: Optional[Dict[Tuple[int, ...], int]] = None,
) -> Tuple:
    """
    Create operators for N two-level emitters and K bosonic modes sharing
    a total of M excitations.

    Physical setup:
    - N two-level emitters: each holds 0 or 1 excitations
    - K bosonic modes: each can hold 0, 1, 2, ..., M excitations
    - Global budget: total occupancy summed over all sites <= M

    The function delegates to create_truncated_operators, which enumerates the
    truncated joint basis and builds each annihilation operator via its matrix
    elements. The operators are ordered: emitters first (sites 0..N-1), then
    modes (sites N..N+K-1).

    Note on conventions: for a two-level emitter, the annihilation operator
    returned here IS the lowering operator sigma^- = |g><e|. Acting on a
    one-excitation state |e> it removes the excitation; its Hermitian
    conjugate sigma^+ raises |g> to |e>. As a protection, modes whose local
    cutoff exceeds the global budget M are clamped to M, since no state with
    more than M photons survives the truncation anyway.

    With ``sparse=True`` the operators are returned as scipy.sparse.csr_matrix
    objects (in lists), built without ever densifying them -- use this for
    large mode counts such as 3D k-space discretizations.

    Args:
        N: Number of two-level emitters
        K: Number of bosonic field modes
        M: Maximum total number of excitations (shared budget)
        sparse: If True, return sparse CSR operators (lists); if False
                (default), return dense numpy arrays as before.
        basis: List of the basis states, output of truncated_basis.
        index: Dictionary mapping (site, occupation) to site index,
               output of truncated_basis.

    Returns:
        Tuple containing:
        - sigma_ops: List of N annihilation (lowering) operators for the
                     emitters. Dense: numpy array of shape (N, dim, dim).
                     Sparse: list of N csr_matrix of shape (dim, dim).
        - mode_ops:  List of K annihilation operators for the modes.
                     Dense: numpy array of shape (K, dim, dim).
                     Sparse: list of K csr_matrix of shape (dim, dim).
        - basis:     List of occupation tuples; tuple positions 0..N-1 refer to
                     emitters, positions N..N+K-1 refer to modes
        - dimension: Dimension of the truncated Hilbert space

    Example:
        For N=2, K=1, M=2 the basis is:
            (0,0,0) vacuum
            (1,0,0), (0,1,0), (0,0,1)   one excitation anywhere
            (1,1,0), (1,0,1), (0,1,1), (0,0,2)   two excitations
        while (1,1,1), ... are excluded because their total exceeds M=2.
    """
    if N < 0 or K < 0 or M < 0:
        raise ValueError("N, K and M must be non-negative")
    if N + K == 0:
        raise ValueError("At least one emitter or mode is required")

    # Emitters: local cutoff 1 (two-level). Modes: local cutoff M (clamped
    # by the global budget inside truncated_basis anyway).
    excitations = [1] * N + [M] * K

    all_ops = create_truncated_operators(excitations, M, sparse=sparse, basis=basis, index=index)  # 10 seconds

    if sparse:
        sigma_ops = all_ops[:N]
        mode_ops = all_ops[N:]
    else:
        sigma_ops = all_ops[:N, :, :]
        mode_ops = all_ops[N:, :, :]

    return sigma_ops, mode_ops


def get_creation_operators(annihilation_ops):
    """
    Return creation operators as Hermitian conjugates of annihilation operators.

    Accepts both dense input (a numpy array of shape (N, dim, dim), as
    returned by the dense constructors) and sparse input (a list or array of
    scipy.sparse matrices). The format of the output matches the input:
    a dense numpy array of shape (N, dim, dim), or a list of sparse matrices.

    Args:
        annihilation_ops: array/list of annihilation operators. Dense input
                          has shape (N, dim, dim); sparse input is a sequence
                          of N sparse matrices of shape (dim, dim).

    Returns:
        Creation operators in the same format (conjugate transpose of the
        annihilation operators).
    """
    if len(annihilation_ops) == 0:
        # Preserve the dense conventions for an empty input.
        return np.empty((0,), dtype=complex)

    if sp.issparse(annihilation_ops[0]):
        return [op.conj().T.tocsr() for op in annihilation_ops]

    return np.transpose(np.asarray(annihilation_ops), (0, 2, 1)).conj()


if __name__ == '__main__':
    main()
