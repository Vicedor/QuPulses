import numpy as np
import qutip as qt
import matplotlib.pyplot as plt
import matplotlib as mpl

from analytical_solution import AnalyticalSolution
from util import physics_functions as ph
from log_neg_map import DrivenAtom


plt.rc('text', usetex=True)
plt.rcParams.update({'font.size': 20})

mpl.rcParams['mathtext.fontset'] = 'stix'
mpl.rcParams['font.family'] = 'STIXGeneral'


eps = 1e-12
T = 5
nT = 1000

w0 = 0.5
Omega = 4


def main():
    analytical_solution = AnalyticalSolution()
    tlist = np.linspace(0, T, nT)

    #entropies = np.zeros(tlist.shape)
    #entropies = qt.parallel_map(distribution_of_modes, tlist, progress_bar='enhanced')
    #for i, t_end in enumerate(tlist):
    #    entropies[i] = distribution_of_modes(t_end)

    plt.figure()
    plt.plot(tlist, analytical_solution.purity(w0, Omega)(tlist), label='Purity')
    plt.plot(tlist, analytical_solution.LdagL(w0, Omega)(tlist), '--',
             label=r'$\langle \hat{\sigma}^+ \hat{\sigma}^- \rangle$')
    #plt.plot(tlist, entropies, '-.', label='Entropy')

    peak1 = analytical_solution.find_first_period(np.array([w0]), np.array([Omega]))
    plt.plot([peak1.x, peak1.x], [0, 1], label='first period')

    peak2 = analytical_solution.find_peak_of_purity(np.array([w0]), np.array([Omega]))
    plt.plot([peak2.x, peak2.x], [0, 1], label='purity peak')

    peak3 = analytical_solution.find_peak_of_LdagL(np.array([w0]), np.array([Omega]))
    plt.plot([peak3.x, peak3.x], [0, 1], '--', label='LdagL peak')

    print(peak1.success, peak2.success, peak3.success)

    plt.xlabel(r'Time $t$ (units of $\gamma^{-1}$)')
    plt.ylabel(r'$\hat{\rho}_{ee}(t)$ / Purity / Entropy')
    plt.legend(loc='upper right')
    plt.xlim([-0.1, 5.1])
    #plt.savefig('atomic_population_purity_and_entropy.svg')
    plt.show()


def distribution_of_modes(t_end: float):
    t_list = np.linspace(0, t_end, 1000)
    driven_atom = DrivenAtom(Delta=w0, Omega=Omega, tlist=t_list)
    vals_in_arms, vecs_in_arms = ph.run_autocorrelation(driven_atom, idx=0, n=1000, trim=False, plot=False)
    vals, vecs = vals_in_arms[0], vecs_in_arms[0]

    sum_vals = np.sum(vals)
    part_func = np.array(vals) / sum_vals
    zero_args = np.argwhere(part_func == 0)
    part_func[zero_args] += eps

    entropy = np.sum(part_func * (1 - part_func))
    #entropy = - np.sum(part_func * np.log(part_func))
    return entropy


if __name__ == '__main__':
    main()
