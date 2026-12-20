import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import pickle

from log_neg_map import eigval_file, takagi_file, eigval_brent_file, takagi_brent_file
from analytical_solution import AnalyticalSolution


eigval = 'eigval'
takagi = 'takagi'

colormap = 'cividis'


def main():
    plot_map(decomposition=eigval)
    plot_map(decomposition=takagi)
    #plot_eigval_brent_map()
    #plot_takagi_brent_map()


def plot_map(decomposition: str):
    if decomposition == eigval:
        file = eigval_file
        file_brent = eigval_brent_file
    elif decomposition == takagi:
        file = takagi_file
        file_brent = takagi_brent_file
    else:
        raise ValueError(f'Unknown decomposition: {decomposition}')

    with open(file, 'rb') as file1:
        dic = pickle.load(file1)
    with open(file_brent, 'rb') as file2:
        dic_brent = pickle.load(file2)

    hs = sorted(dic.keys())
    nrm = mpl.colors.Normalize(0, 0.55)

    anso = AnalyticalSolution()

    for h in hs:
        sub_dic = dic[h]
        hs_brent = dic_brent.keys()
        h_brent = None
        for h2 in hs_brent:
            if np.isclose(h2, h):
                h_brent = h2

        OmegaRs = sub_dic['OmegaRs']
        Ts = sub_dic['Ts']
        max_log_negativity = sub_dic['max_log_negativity']

        if OmegaRs[0] > OmegaRs[-1]:
            OmegaRs = np.flip(OmegaRs)
            Ts = np.flip(Ts)
            max_log_negativity = np.flip(max_log_negativity)

        if h_brent != None:
            sub_dic_brent = dic_brent[h_brent]
            OmegaRs_max = sub_dic_brent['OmegaRs']
            Ts_max = sub_dic_brent['Ts']
        else:
            argmax_log_neg_Ts = np.argmax(max_log_negativity, axis=0)
            OmegaRs_max = OmegaRs[argmax_log_neg_Ts]
            Ts_max = Ts

        plt.pcolormesh(Ts, OmegaRs, max_log_negativity, norm=nrm, cmap=colormap)
        plt.plot(Ts_max, OmegaRs_max, color='firebrick', linewidth=2.5)
        start = 4
        end = -1
        Omegas = (2 * OmegaRs * h / (1 + h ** 2))[start:end]
        Deltas = (OmegaRs * (1 - h ** 2) / (1 + h ** 2))[start:end]
        res1 = anso.find_peak_of_LdagL(Deltas, Omegas)
        #res2 = anso.find_first_period(Deltas, Omegas)
        res3 = anso.find_peak_of_purity(Deltas, Omegas)
        print(res1.success, res1.message)
        #print(res2.success, res2.message)
        print(res3.success, res3.message)
        plt.plot(Ts[start:end], res1.x, '--', color='tab:orange', linewidth=2.5)
        #plt.plot(Ts[start:end], res2.x, '-.', color='purple', linewidth=2.5)
        plt.plot(Ts[start:end], res3.x, '-.', color='purple', linewidth=2.5)

        plt.ylim([0, 10])
        plt.xlim([0, 10])
        plt.xlabel('Integration time')
        plt.ylabel(r'$\Omega_R$')
        plt.title(f'Max log. negativity for $h$ = {h:.2f}')
        colorbar = plt.colorbar()
        colorbar.set_ticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
        plt.tight_layout()
        plt.savefig(f'{decomposition}_map_h_is_{h:.1f}.png')
        plt.show()


def plot_eigval_brent_map():
    with open(eigval_brent_file, 'rb') as file:
        dic = pickle.load(file)

    hs = sorted(dic)

    nrm = mpl.colors.Normalize(0, 0.55)

    full_max_log_negativity = []
    plt.figure()
    for h in hs:
        sub_dic = dic[h]
        OmegaRs = sub_dic['OmegaRs']
        max_log_negativity = sub_dic['max_log_negativity']
        print(h, np.argwhere(max_log_negativity == 0))
        full_max_log_negativity.append(max_log_negativity)
        max_index = np.argmax(max_log_negativity)
        plt.plot(OmegaRs, max_log_negativity)
    plt.show()

    full_max_log_negativity = np.array(full_max_log_negativity)
    print(full_max_log_negativity.shape)

    max_i, max_j = np.unravel_index(np.argmax(full_max_log_negativity), shape=full_max_log_negativity.shape)

    plt.pcolormesh(OmegaRs, hs, full_max_log_negativity, norm=nrm, cmap=colormap)
    plt.plot(OmegaRs[max_j], hs[max_i], 'x')
    plt.xlabel(r'$\Omega_R / \gamma$')
    plt.ylabel(r'$h$')
    plt.title(r'Maximum log. neg. for $h$ and $\Omega_R$ pairs.')
    colorbar = plt.colorbar()
    colorbar.set_ticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    plt.tight_layout()
    plt.savefig('eigval_brent_map.png')
    plt.show()


def plot_takagi_brent_map():
    with open(takagi_brent_file, 'rb') as file:
        dic = pickle.load(file)

    hs = sorted(dic)

    nrm = mpl.colors.Normalize(0, 0.55)

    full_max_log_negativity = []
    plt.figure()
    for h in hs:
        sub_dic = dic[h]
        OmegaRs = sub_dic['OmegaRs']
        max_log_negativity = sub_dic['max_log_negativity']
        full_max_log_negativity.append(max_log_negativity)
        max_index = np.argmax(max_log_negativity)
        plt.plot(OmegaRs, max_log_negativity)
    plt.show()

    full_max_log_negativity = np.array(full_max_log_negativity)

    max_i, max_j = np.unravel_index(np.argmax(full_max_log_negativity), shape=full_max_log_negativity.shape)

    plt.pcolormesh(OmegaRs, hs, full_max_log_negativity, norm=nrm, cmap=colormap)
    plt.plot(OmegaRs[max_j], hs[max_i], 'x')
    plt.xlabel(r'$\Omega_R / \gamma$')
    plt.ylabel(r'$h$')
    plt.title(r'Maximum log. neg. for $h$ and $\Omega_R$ pairs.')
    colorbar = plt.colorbar()
    colorbar.set_ticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    plt.tight_layout()
    plt.savefig('takagi_brent_map.png')
    plt.show()


if __name__ == '__main__':
    main()
