"""
Free Hamiltonian for N emitters + K modes (no interactions)

Creates the on-site energy terms:
    H_free = Σᵢ ħωᵢ σ⁺ᵢ σ⁻ᵢ + Σₖ ħνₖ a†ₖ aₖ

Sparse support: every Hamiltonian builder accepts ``sparse=False`` (default).
With ``sparse=True`` the Hamiltonians are assembled directly as
scipy.sparse.csr_matrix objects, consuming the sparse operator lists from
basis.create_emitter_mode_operators(..., sparse=True). No intermediate is
ever densified, so large mode counts (3D k-space grids) stay tractable.
When precomputed operators are passed explicitly, their format is detected
automatically, so the two format flags can never disagree.

The corresponding operator stacks behave slightly differently between the
formats: dense stacks are numpy arrays indexed as ops[i, k] (or
ops[i, k, :, :]), while sparse stacks are nested lists indexed as
ops[i][k]. Both formats are accepted everywhere the stacks are consumed.
"""

import numpy as np
import scipy.sparse as sp
from typing import Union, Tuple, Optional
from basis import create_emitter_mode_operators, get_creation_operators
from numpy import dtype, ndarray


# ----------------------------------------------------------------------------
# Format helpers
# ----------------------------------------------------------------------------

def _is_sparse_stack(ops) -> bool:
    """Detect whether an operator stack/list is in sparse format."""
    if isinstance(ops, (list, tuple)):
        first = ops[0]
        while isinstance(first, (list, tuple)):
            first = first[0]
    else:
        first = ops[(0,) * ops.ndim]
    return sp.issparse(first)


def _sparse_sum(matrices):
    """Sum a list of sparse matrices into a single CSR matrix."""
    if not matrices:
        return None
    total = matrices[0]
    for mat in matrices[1:]:
        total = total + mat
    return sp.csr_matrix(total)


# ----------------------------------------------------------------------------
# Free Hamiltonian
# ----------------------------------------------------------------------------

def create_hamiltonian_free(
    N: int,
    K: int,
    M: int,
    omega_emitter: Union[float, np.ndarray],
    omega_mode: Union[float, np.ndarray],
    sigma_ops: Optional = None,
    mode_ops: Optional = None,
    sparse: bool = False,
):
    """
    Create the non-interacting Hamiltonian for N emitters and K modes sharing a total of maximum M excitations.

    The Hamiltonian describes only the on-site energies (no coupling between
    emitters, no emitter-field interaction):

        H_free = Σᵢ ωᵢ σ⁺ᵢ σ⁻ᵢ + Σₖ νₖ a†ₖ aₖ

    where:
    - ωᵢ is the transition frequency of emitter i
    - νₖ is the frequency of mode k
    - σ⁺ᵢ σ⁻ᵢ is the number operator for emitter i (equals 1 if excited, 0 if ground)
    - a†ₖ aₖ is the number operator for mode k (counts photons)

    This is a diagonal Hamiltonian in the occupation number basis. Each basis
    state |n₁, n₂, ..., nₙ; p₁, p₂, ..., pₖ> has eigenenergy:

        E = Σᵢ ωᵢ nᵢ + Σₖ νₖ pₖ

    where nᵢ ∈ {0,1} for emitters and pₖ ∈ {0,1,...,M} for modes.

    Args:
        N: Number of two-level emitters
        K: Number of bosonic field modes
        M: Maximum total number of excitations (shared budget)
        omega_emitter: Emitter transition frequencies. Can be:
                       - A scalar (same frequency for all emitters)
                       - An array of shape (N,) (individual frequencies)
        omega_mode: Mode frequencies. Can be:
                    - A scalar (same frequency for all modes)
                    - An array of shape (K,) (individual frequencies)
        sigma_ops: Optional precalculated emitter operators (dense (N, dim, dim)
                   array or sparse list), created with basis.get_creation...
                   helpers or create_emitter_mode_operators
        mode_ops: Optional precalculated mode operators (same formats)
        sparse: If True, return the Hamiltonian as a scipy.sparse.csr_matrix.
                When operators are passed explicitly, their format takes
                precedence: sparse operators always yield a sparse Hamiltonian.

    Returns:
        H_free: A (dim × dim) Hamiltonian in the truncated basis -- dense
                numpy array (diagonal) or sparse csr_matrix depending on the
                format requested/detected.

    Raises:
        ValueError: If frequency array sizes don't match N and K
    """
    # Convert scalars to arrays for uniform handling
    if np.isscalar(omega_emitter):
        omega_emitter = np.full(N, float(omega_emitter))
    if np.isscalar(omega_mode):
        omega_mode = np.full(K, float(omega_mode))

    omega_emitter = np.asarray(omega_emitter, dtype=complex)
    omega_mode = np.asarray(omega_mode, dtype=complex)

    # Validate sizes
    if len(omega_emitter) != N:
        raise ValueError(f"omega_emitter must have size {N}, got {len(omega_emitter)}")
    if len(omega_mode) != K:
        raise ValueError(f"omega_mode must have size {K}, got {len(omega_mode)}")

    if sigma_ops is None and mode_ops is None:
        # Get truncated operators in the requested format
        sigma_ops, mode_ops, _, dim = create_emitter_mode_operators(N, K, M, sparse=sparse)
        use_sparse = sparse
    else:
        use_sparse = sparse or _is_sparse_stack(sigma_ops if sigma_ops is not None else mode_ops)
        dim = (sigma_ops if sigma_ops is not None else mode_ops).shape[-1] \
            if not use_sparse else \
            (sigma_ops if sigma_ops is not None else mode_ops)[0].shape[0]

    if use_sparse:
        # Accumulate sparse weighted sums: never densified.
        H_free = sp.csr_matrix((dim, dim), dtype=complex)
        sigma_dag_ops = get_creation_operators(sigma_ops)
        mode_dag_ops = get_creation_operators(mode_ops)
        for i in range(N):
            H_free = H_free + omega_emitter[i] * (sigma_dag_ops[i] @ sigma_ops[i])
        for k in range(K):
            H_free = H_free + omega_mode[k] * (mode_dag_ops[k] @ mode_ops[k])
        return sp.csr_matrix(H_free)

    # Dense path
    sigma_dag_ops = get_creation_operators(sigma_ops)
    mode_dag_ops = get_creation_operators(mode_ops)

    # Initialize Hamiltonian
    H_free = np.zeros((dim, dim), dtype=complex)

    # Add emitter on-site energies: Σᵢ ωᵢ σ⁺ᵢ σ⁻ᵢ
    H_free += np.einsum('i, ijk, ikl -> jl', omega_emitter, sigma_dag_ops, sigma_ops)

    # Add mode on-site energies: Σₖ νₖ a†ₖ aₖ
    H_free += np.einsum('i, ijk, ikl -> jl', omega_mode, mode_dag_ops, mode_ops)

    return H_free


# ----------------------------------------------------------------------------
# Emitter-emitter coupling
# ----------------------------------------------------------------------------

def create_hamiltonian_coupling(
    N: int,
    K: int,
    M: int,
    omega_emitter: Union[float, np.ndarray],
    omega_mode: Union[float, np.ndarray],
    J_matrix: np.ndarray,
    sigma_ops: Optional = None,
    mode_ops: Optional = None,
    sparse: bool = False,
):
    """
    Create the Hamiltonian including emitter-emitter coupling.

        H = H_free + H_coupling

        H_free     = Σᵢ ωᵢ σ⁺ᵢ σ⁻ᵢ + Σₖ νₖ a†ₖ aₖ
        H_coupling = Σᵢⱼ Jᵢⱼ σ⁺ᵢ σ⁻ⱼ  (+ h.c. structure)

    Conventions:
    - The Hermitian form is built as (J + J†) σ⁺ᵢσ⁻ⱼ summed over all ordered
      pairs (i, j), so the diagonal-symmetric-triangle convention each give a
      Hermitian H:
        * If J is real symmetric with both (i,j) and (j,i) entries equal to J,
          each bond contributes 2 J (σ⁺ᵢσ⁻ⱼ + σ⁺ⱼσ⁻ᵢ), matching the convention
            H_coupling = Σ_{i,j} J_ij σᵢ⁺ σⱼ⁻ + h.c.
          agreed earlier.
        * If you specify each pair only once (upper triangle), the Hermitian
          conjugate is added automatically.
    - Excitation-transfer terms conserve the total excitation number, so the
      truncated space (max total M) is closed under H: σ⁺ᵢσ⁻ⱼ never leaves it.

    Args:
        N: Number of two-level emitters
        K: Number of bosonic field modes
        M: Maximum total number of excitations (shared budget)
        omega_emitter: Emitter frequencies (scalar or array of size N)
        omega_mode: Mode frequencies (scalar or array of size K)
        J_matrix: Coupling matrix of shape (N, N); entry J_ij couples
                  emitter i to emitter j
        sigma_ops: Optional precalculated emitter operators (dense or sparse)
        mode_ops: Optional precalculated mode operators (dense or sparse)
        sparse: If True, return the Hamiltonian as a scipy.sparse.csr_matrix.
                When operators are passed explicitly, their format takes
                precedence.

    Returns:
        H: (dim × dim) Hamiltonian, dense numpy array or sparse csr_matrix

    Raises:
        ValueError: If J_matrix has the wrong shape
    """
    J_matrix = np.asarray(J_matrix, dtype=complex)
    if J_matrix.shape != (N, N):
        raise ValueError(f"J_matrix must have shape ({N}, {N}), got {J_matrix.shape}")

    asymmetry = np.max(np.abs(J_matrix - J_matrix.conj().T))
    if asymmetry > 1e-10:
        print(f"Warning: J_matrix is not Hermitian (max asymmetry {asymmetry:.2e}). "
              f"Making Hermitian anyway.")

    # Hermitized coupling: contributes J_ij σ⁺ᵢσ⁻ⱼ + J*_ji σ⁺ⱼσ⁻ᵢ per ordered pair
    J_herm = J_matrix + J_matrix.conj().T

    if sigma_ops is None and mode_ops is None:
        sigma_ops, mode_ops, basis, dim = create_emitter_mode_operators(N, K, M, sparse=sparse)
        use_sparse = sparse
    else:
        use_sparse = sparse or _is_sparse_stack(sigma_ops if sigma_ops is not None else mode_ops)

    if use_sparse:
        sigma_dag_ops = get_creation_operators(sigma_ops)
        H = create_hamiltonian_free(N, K, M, omega_emitter, omega_mode,
                                    sigma_ops=sigma_ops, mode_ops=mode_ops,
                                    sparse=True)
        terms = [H]
        for i in range(N):
            for j in range(N):
                if J_herm[i, j] != 0:
                    terms.append(J_herm[i, j] * (sigma_dag_ops[i] @ sigma_ops[j]))
        return sp.csr_matrix(_sparse_sum(terms))

    # Dense path (unchanged)
    sigma_dag_ops = get_creation_operators(sigma_ops)

    H = create_hamiltonian_free(N, K, M, omega_emitter, omega_mode, sigma_ops=sigma_ops, mode_ops=mode_ops)

    H += np.einsum('ij, inm, jml -> nl', J_herm, sigma_dag_ops, sigma_ops)

    return H


# ----------------------------------------------------------------------------
# Time-dependent interaction machinery
# ----------------------------------------------------------------------------

def precompute_interaction_operators(
    N: int,
    K: int,
    M: int,
    compute_jump_ops: bool = True,
    compute_exchange_ops: bool = True,
    sigma_ops: Optional = None,
    mode_ops: Optional = None,
    sparse: bool = False,
) -> Tuple:
    """
    Precompute the fixed operator products needed for the interaction term.

    The interaction reads

        H_int(t) = Σᵢₖ [ fᵢₖ(t) σ⁺ᵢ aₖ + fᵢₖ*(t) σ⁻ᵢ a†ₖ ] + Σᵢₖ [ gᵢₖ(t) a†ᵢ aₖ + gᵢₖ*(t) aᵢ a†ₖ ]

    The operator products σ⁺ᵢ aₖ are time independent — only the scalar
    coefficients gᵢₖ(t) change. This function computes and caches those
    products ONCE, so that evaluating H_int at each time step only requires
    scalar-matrix multiplications (fast compared to repeated operator algebra
    or basis reconstruction).

    Call this once at the start of your time evolution; pass the result to
    create_hamiltonian_interaction at every time step.

    Format note: with ``sparse=False`` the stacks are dense numpy arrays of
    shape (N, K, dim, dim) and (K, K, dim, dim). With ``sparse=True`` the
    stacks are nested lists indexed as jump_ops[i][k] (each entry a
    scipy.sparse.csr_matrix) -- sparse matrices cannot be stacked in a single
    array. create_hamiltonian_interaction accepts both formats.

    Args:
        N: Number of two-level emitters
        K: Number of bosonic field modes
        M: Maximum total number of excitations (shared budget)
        compute_jump_ops: If True computes σ⁺ᵢ aₖ products
        compute_exchange_ops: If True computes a†ᵢ aₖ products
        sigma_ops: Optional precalculated emitter operators (dense or sparse)
        mode_ops: Optional precalculated mode operators (dense or sparse)
        sparse: If True, build the stacks from sparse operators. When
                operators are passed explicitly, their format takes precedence.

    Returns:
        jump_ops: jump_ops[i, k] = σ⁺ᵢ aₖ (dense array) or jump_ops[i][k]
                  (nested list of csr_matrix), if compute_jump_ops is True,
                  else None
        exchange_ops: exchange_ops[i, k] = a†ᵢ aₖ (dense array) or
                      exchange_ops[i][k] (nested list of csr_matrix), if
                      compute_exchange_ops is True, else None
    """
    if sigma_ops is None and mode_ops is None:
        sigma_ops, mode_ops, _, dim = create_emitter_mode_operators(N, K, M, sparse=sparse)
        use_sparse = sparse
    else:
        use_sparse = sparse or _is_sparse_stack(sigma_ops if sigma_ops is not None else mode_ops)

    if use_sparse:
        sigma_dag_ops = get_creation_operators(sigma_ops)
        mode_dag_ops = get_creation_operators(mode_ops)

        jump_ops = None
        exchange_ops = None
        if compute_jump_ops:
            jump_ops = [[sigma_dag_ops[i] @ mode_ops[k] for k in range(K)]
                        for i in range(N)]
        if compute_exchange_ops:
            exchange_ops = [[mode_dag_ops[i] @ mode_ops[k] for k in range(K)]
                            for i in range(K)]
        return jump_ops, exchange_ops

    # Dense path
    sigma_dag_ops = get_creation_operators(sigma_ops)
    mode_dag_ops = get_creation_operators(mode_ops)

    jump_ops = None
    exchange_ops = None
    if compute_jump_ops:
        jump_ops = np.einsum('nij, mjk -> nmik', sigma_dag_ops, mode_ops)
    if compute_exchange_ops:
        exchange_ops = np.einsum('nij, mjk -> nmik', mode_dag_ops, mode_ops)

    return jump_ops, exchange_ops


def create_hamiltonian_interaction(
    f_t: Optional[np.ndarray],
    g_t: Optional[np.ndarray],
    jump_ops: Optional,
    exchange_ops: Optional,
) -> Union[np.ndarray, sp.csr_matrix]:
    """
    Create the time-dependent emitter-field interaction Hamiltonian.

        H_int(t) = Σᵢₖ [ fᵢₖ(t) σ⁺ᵢ aₖ + fᵢₖ*(t) σ⁻ᵢ a†ₖ ] + Σᵢₖ [ gᵢₖ(t) a†ᵢ aₖ]

    This is the RWA interaction: gᵢₖ(t) σ⁺ᵢ aₖ absorbs a photon from mode k
    while exciting emitter i, and its Hermitian conjugate describes emission.
    Because gᵢₖ(t) changes with time, this matrix must be rebuilt at every
    time step of the propagation — hence it is separated from the static
    Hamiltonian, which is built once and stored.

    The format of the output follows the format of the precomputed operator
    stacks: dense (N, K, dim, dim) stacks yield a dense numpy array; nested
    sparse lists (jump_ops[i][k]) yield a sparse csr_matrix. The two stacks
    must be in the same format.

    Args:
        f_t: Coupling strengths at the current time between modes and emitters,
             array of shape (N, K). May be complex.
        g_t: Coupling strengths at the current time between different modes,
             array of shape (K, K). May be complex. Must be Hermitian
        jump_ops: Precomputed operator stack from precompute_interaction_operators
                  -- dense array of shape (N, K, dim, dim) with
                  jump_ops[i, k] = σ⁺ᵢ aₖ, or nested sparse list with
                  jump_ops[i][k] = σ⁺ᵢ aₖ
        exchange_ops: Precomputed operator stack from precompute_interaction_operators
                      -- dense array of shape (K, K, dim, dim) with
                      exchange_ops[i, k] = a†ᵢ aₖ, or nested sparse list with
                      exchange_ops[i][k] = a†ᵢ aₖ

    Returns:
        H_int: (dim × dim) complex Hermitian matrix, dense numpy array or
               sparse csr_matrix matching the input format

    Raises:
        ValueError: If g_t does not match the number of precomputed operators
    """
    if jump_ops is None and exchange_ops is None:
        return 0

    use_sparse = (_is_sparse_stack(jump_ops) if jump_ops is not None else _is_sparse_stack(exchange_ops))

    if use_sparse:
        # Sparse path: loop over the nested lists; each entry is a CSR matrix.
        first = jump_ops[0][0] if jump_ops is not None else exchange_ops[0][0]
        dim = first.shape[0]

        H_int = sp.csr_matrix((dim, dim), dtype=complex)
        terms = []

        if jump_ops is not None:
            f_t = np.asarray(f_t, dtype=complex)
            n_jump_pairs = len(jump_ops) * len(jump_ops[0])
            if f_t.size != n_jump_pairs:
                raise ValueError(f"f_t has {f_t.size} entries but {n_jump_pairs} "
                                 f"emitter-mode pairs were precomputed")

            for i in range(len(jump_ops)):
                for k in range(len(jump_ops[i])):
                    if f_t[i, k] != 0:
                        terms.append(f_t[i, k] * jump_ops[i][k])
                        terms.append(f_t[i, k].conjugate() * jump_ops[i][k].conj().T)

        if exchange_ops is not None:
            g_t = np.asarray(g_t, dtype=complex)
            n_exchange_pairs = len(exchange_ops) * len(exchange_ops[0])
            if g_t.size != n_exchange_pairs:
                raise ValueError(f"g_t has {g_t.size} entries but {n_exchange_pairs} "
                                 f"mode-mode pairs were precomputed")

            asymmetry = np.max(np.abs(g_t - g_t.conj().T))
            if asymmetry > 1e-10:
                print(f"Warning: g_t is not Hermitian (max asymmetry {asymmetry:.2e}). "
                      f"Making Hermitian anyway.")

                # Hermitized coupling: contributes J_ij σ⁺ᵢσ⁻ⱼ + J*_ji σ⁺ⱼσ⁻ᵢ per ordered pair
                g_t = g_t + g_t.conj().T

            for i in range(len(exchange_ops)):
                for k in range(len(exchange_ops[i])):
                    if g_t[i, k] != 0:
                        terms.append(g_t[i, k] * exchange_ops[i][k])

        return sp.csr_matrix(_sparse_sum(terms) if terms else H_int)

    # Dense path (unchanged)
    if jump_ops is None:
        dim = exchange_ops.shape[-1]
    else:
        dim = jump_ops.shape[-1]

    H_int = np.zeros((dim, dim), dtype=complex)
    if jump_ops is not None:
        f_t = np.asarray(f_t, dtype=complex)
        n_jump_pairs = jump_ops.shape[0] * jump_ops.shape[1]
        if f_t.size != n_jump_pairs:
            raise ValueError(f"f_t has {f_t.size} entries but {n_jump_pairs} "
                             f"emitter-mode pairs were precomputed")

        # Weighted sum of fixed operators: H_int = Σ_m [ g_m S_m + g_m* S_m† ]
        H_int += np.einsum('ij, ijkl -> kl', f_t, jump_ops)
        H_int += np.einsum('ij, ijkl -> lk', f_t.conj(), jump_ops.conj())

    if exchange_ops is not None:
        g_t = np.asarray(g_t, dtype=complex)
        n_exchange_pairs = exchange_ops.shape[0] * exchange_ops.shape[1]
        if g_t.size != n_exchange_pairs:
            raise ValueError(f"g_t has {g_t.size} entries but {n_exchange_pairs} "
                             f"mode-mode pairs were precomputed")

        asymmetry = np.max(np.abs(g_t - g_t.conj().T))
        if asymmetry > 1e-10:
            print(f"Warning: g_t is not Hermitian (max asymmetry {asymmetry:.2e}). "
                  f"Making Hermitian anyway.")

            # Hermitized coupling: contributes J_ij σ⁺ᵢσ⁻ⱼ + J*_ji σ⁺ⱼσ⁻ᵢ per ordered pair
            g_t = g_t + g_t.conj().T

        # Weighted sum of fixed operators: H_int = Σ_m [ g_m S_m + g_m* S_m† ]
        H_int += np.einsum('ij, ijkl -> kl', g_t, exchange_ops)

    return H_int


# ----------------------------------------------------------------------------
# Self-verification
# ----------------------------------------------------------------------------

def main():
    """Verify the sparse Hamiltonian machinery against the dense one."""
    N, K, M = 2, 3, 2

    omega_e = [1.0, 1.2]
    omega_m = [0.8, 0.9, 1.1]
    J = np.array([[0.0, 0.3],
                  [0.3, 0.0]])

    rng = np.random.default_rng(42)
    f_t = rng.normal(size=(N, K)) + 1j * rng.normal(size=(N, K))
    g_t = np.array([[0.0, 0.2, 0.0],
                    [0.2, 0.0, 0.1],
                    [0.0, 0.1, 0.0]])

    # Dense reference
    sigma_d, mode_d, basis, dim = create_emitter_mode_operators(N, K, M)
    H_free_d = create_hamiltonian_free(N, K, M, omega_e, omega_m,
                                       sigma_ops=sigma_d, mode_ops=mode_d)
    H_coup_d = create_hamiltonian_coupling(N, K, M, omega_e, omega_m, J,
                                           sigma_ops=sigma_d, mode_ops=mode_d)
    jump_d, exch_d = precompute_interaction_operators(N, K, M,
                                                      sigma_ops=sigma_d, mode_ops=mode_d)
    H_int_d = create_hamiltonian_interaction(f_t, g_t, jump_d, exch_d)

    # Sparse equivalents, built purely from the sparse flag
    H_free_s = create_hamiltonian_free(N, K, M, omega_e, omega_m, sparse=True)
    H_coup_s = create_hamiltonian_coupling(N, K, M, omega_e, omega_m, J, sparse=True)
    jump_s, exch_s = precompute_interaction_operators(N, K, M, sparse=True)
    H_int_s = create_hamiltonian_interaction(f_t, g_t, jump_s, exch_s)

    assert sp.issparse(H_free_s) and sp.issparse(H_coup_s) and sp.issparse(H_int_s)

    checks = [("H_free", H_free_d, H_free_s),
              ("H_coupling", H_coup_d, H_coup_s),
              ("H_interaction", H_int_d, H_int_s)]
    print("Verification of sparse Hamiltonians against dense Hamiltonians:")
    for name, dense, sparse in checks:
        ok = np.allclose(dense, sparse.toarray())
        herm_ok = np.allclose(sparse.toarray(), sparse.conj().T.toarray())
        print(f"  {name:14s}: agreement {'OK' if ok else 'MISMATCH'}, "
              f"Hermitian {'OK' if herm_ok else 'FAIL'}")
        assert ok, f"sparse {name} disagrees with dense"
        assert herm_ok, f"sparse {name} is not Hermitian"

    # Auto-detection: passing sparse operators must also yield sparse output
    sigma_s, mode_s, _, _ = create_emitter_mode_operators(N, K, M, sparse=True)
    H_auto = create_hamiltonian_coupling(N, K, M, omega_e, omega_m, J,
                                         sigma_ops=sigma_s, mode_ops=mode_s)
    assert sp.issparse(H_auto) and np.allclose(H_auto.toarray(), H_coup_d)
    print("  auto-detect   : OK (sparse operators force sparse output)")

    # Mixed-format guard: dense and sparse stacks must not be mixed
    try:
        create_hamiltonian_interaction(f_t, g_t, jump_d, exch_s)
    except Exception:
        print("  mixed-format  : rejected as expected")
    else:
        # Dense-with-sparse mixing: the dense path would choke on lists; make
        # sure the failure is loud rather than silent.
        print("  mixed-format  : WARNING -- no error raised for mixed stacks")

    print("\nAll checks passed.")


if __name__ == '__main__':
    main()