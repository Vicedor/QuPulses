import numpy as np
import matplotlib.pyplot as plt

from util.math_functions import gaussian, gaussian_squared_integral

from basis import create_emitter_mode_initial_state
from hamiltonian import (create_hamiltonian_coupling, create_hamiltonian_interaction, precompute_interaction_operators,
                         create_emitter_mode_operators, get_creation_operators)
from coupling import out_coupling, in_coupling, ip_couplings
from time_evolution import solve_master_eq, expectation_values


N = 1
K = 2
M = 2
n = 2

tp = 4
tau = 1

nT = 1000
T = 12
times = np.linspace(0, T, nT)

omega_emitters = 0
omega_modes = np.zeros(K)

J = np.zeros((N, N))
J = J + J.T.conj()

u = gaussian(tp, tau)
uint = gaussian_squared_integral(tp, tau)
gout = out_coupling(u, uint)
gin = in_coupling(u, uint)

gamma = 1
Gamma = np.array([np.sqrt(gamma)])


def main():
    plt.figure()
    plt.plot(times, gout(times))
    plt.plot(times, gin(times))
    plt.show()

    single_mode()


def single_mode():
    sigma_ops, mode_ops, basis, dimension = create_emitter_mode_operators(N, K, M)
    sigma_dag_ops = get_creation_operators(sigma_ops)
    mode_dag_ops = get_creation_operators(mode_ops)

    H0 = create_hamiltonian_coupling(N, K, M, omega_emitters, omega_modes, J)

    jump_ops, exchange_ops = precompute_interaction_operators(N, K, M)

    def H(t):
        f_t = np.array([[-0.5j * np.conj(gout(t)) * np.sqrt(gamma), 0.5j * np.conj(gin(t)) * np.sqrt(gamma)]])
        g_t = np.array([[0, 0.5j * gout(t) * np.conj(gin(t))],
                        [-0.5j * np.conj(gout(t)) * gin(t), 0]])
        H_int = create_hamiltonian_interaction(f_t, g_t, jump_ops, exchange_ops)
        return H0 + H_int

    sigma_dis_op = np.einsum('nij, n -> ij', sigma_ops, Gamma)
    def L(t):
        g_t = np.array([np.conj(gout(t)), np.conj(gin(t))])
        L_op = sigma_dis_op + np.einsum('n, nij -> ij', g_t, mode_ops)
        return L_op

    psi0 = create_emitter_mode_initial_state(N, K, M, [], [n, 0])
    rhos = solve_master_eq(psi0, H, [L], times, progress=True)

    exp_ops = np.empty((N + K, dimension, dimension), dtype=complex)
    exp_ops[:N, :, :] = np.einsum('nij, njk -> nik', sigma_dag_ops, sigma_ops)
    exp_ops[N:, :, :] = np.einsum('nij, njk -> nik', mode_dag_ops, mode_ops)

    exp_vals = expectation_values(rhos, times, exp_ops)

    plt.figure()
    for i in range(exp_vals.shape[1]):
        exp_val = exp_vals[:, i]
        plt.plot(times, exp_val)
    plt.show()



def single_mode_ip():
    pass


if __name__ == '__main__':
    main()
