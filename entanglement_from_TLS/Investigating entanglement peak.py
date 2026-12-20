import numpy as np
import qutip as qt
import matplotlib.pyplot as plt


gamma = 1

h = 0.6
OmegaR = 8

Delta = OmegaR * (1 - h**2) / (1 + h**2)
Omega = 2 * OmegaR * h / (1 + h**2)

T = 2
nT = 1000
times = np.linspace(0, T, nT)

N = 2
sigma = qt.destroy(N)
psi0 = qt.basis(N, 0)

H = Delta * sigma.dag() @ sigma + Omega / 2 * (sigma + sigma.dag())
L = np.sqrt(gamma) * sigma

result: qt.solver.Result = qt.mesolve(H, psi0, times, [L], e_ops=[sigma.dag() @ sigma],
                                       options={'store_states': True})
result2: qt.solver.Result = qt.mesolve(H, psi0, times, [], e_ops=[sigma.dag() @ sigma],
                                       options={'store_states': True})

purities = np.array([state.purity() for state in result.states])

plt.figure()
plt.plot(times, result.expect[0])
plt.plot(times, purities)
plt.plot(times, result.expect[0] * purities)
#plt.plot(times, result2.expect[0])
plt.plot([3 * np.pi / OmegaR, 3 * np.pi / OmegaR], [0, 1])
plt.show()
