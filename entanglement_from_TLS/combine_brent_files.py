import pickle

import numpy as np

file1 = r'eigval_log_neg_map_brent.pkl'
file2 = r'eigval_brent_log_neg_map_patch.pkl'
save_file = r'eigval_log_neg_map_brent_combined.pkl'


with open(file1, 'rb') as f1:
    dic1 = pickle.load(f1)

with open(file2, 'rb') as f2:
    dic2 = pickle.load(f2)


dic = {}

hs1 = sorted(dic1.keys())
hs2 = sorted(dic2.keys())

for h in hs1:
    subdic = {}
    if h in hs2:
        subdic1 = dic1[h]
        subdic2 = dic2[h]

        OmegaRs1 = subdic1['OmegaRs']
        Ts1 = subdic1['Ts']
        max_log_negativity1 = subdic1['max_log_negativity']

        OmegaRs2 = subdic2['OmegaRs']
        Ts2 = subdic2['Ts']
        max_log_negativity2 = subdic2['max_log_negativity']

        Ts = np.zeros(OmegaRs1.shape)
        max_log_negativity = np.zeros(OmegaRs1.shape)

        for i in range(OmegaRs1.shape[0]):
            if Ts1[i] == 0:
                if OmegaRs1[i] in OmegaRs2:
                    j = np.argwhere(OmegaRs2 == OmegaRs1[i])
                    Ts[i] = Ts2[j]
                    max_log_negativity[i] = max_log_negativity2[j]
                else:
                    Ts[i] = Ts1[i]
                    max_log_negativity[i] = max_log_negativity1[i]
            else:
                Ts[i] = Ts1[i]
                max_log_negativity[i] = max_log_negativity1[i]

        subdic['OmegaRs'] = OmegaRs1
        subdic['Ts'] = Ts
        subdic['h'] = h
        subdic['max_log_negativity'] = max_log_negativity

    else:
        subdic = dic1[h]

    dic[h] = subdic


with open(save_file, 'wb') as f:
    pickle.dump(dic, f)

