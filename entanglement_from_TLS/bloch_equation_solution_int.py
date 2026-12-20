import numpy as np
import qutip as qt
import matplotlib.pyplot as plt
import random
from scipy.optimize import root_scalar


gamma = 1
h = 0.3
OmegaR = 3

Omega = 2 * OmegaR * h / (1 + h ** 2)
Delta = OmegaR * (1 - h ** 2) / (1 + h ** 2)

T = 10
nT = 1000
times = np.linspace(0, T, nT)

sigma = qt.destroy(2)
sigmaz = sigma.dag() @ sigma - sigma @ sigma.dag()
psi0 = qt.basis(2, 0)

H = Delta * sigma.dag() @ sigma - Omega / 2 * (sigma.dag() + sigma)
L = gamma * sigma

e_ops = [sigma, sigma.dag(), sigmaz]

result: qt.solver.Result = qt.mesolve(H, psi0, times, c_ops=[L], e_ops=e_ops, options={'store_states': True})


# Analytical solutions from Noh and Jhe
gamma_t = gamma / 2

Q = (Delta**2 + Omega**2) / 3 - (gamma_t - gamma) ** 2 / 9
R = (gamma_t - gamma) / 54 * (9 * (2 * Delta ** 2 - Omega ** 2) + 2 * (gamma_t - gamma) ** 2)
Splus = np.cbrt(R + np.sqrt(R**2 + Q**3))
Sminus = np.cbrt(R - np.sqrt(R**2 + Q**3))
alpha = (2 * gamma_t + gamma) / 3
a = alpha - (Splus + Sminus)
p = alpha + (Splus + Sminus) / 2
q = np.sqrt(3) / 2 * (Splus - Sminus)

delta = (a - p) ** 2 + q**2

u0 = 0
u1 = 0
u2 = Delta * Omega / 2
us = Delta * Omega / 2 / (Delta ** 2 + gamma_t * (gamma_t + Omega**2 / gamma))

v0 = 0
v1 = Omega / 2
v2 = - gamma_t * Omega / 2
vs = gamma_t * Omega / 2 / (Delta ** 2 + gamma_t * (gamma_t + Omega**2 / gamma))

w0 = 1
w1 = 0
w2 = - Omega ** 2
ws = (Delta ** 2 + gamma_t ** 2) / (Delta ** 2 + gamma_t * (gamma_t + Omega**2 / gamma))

Au = (u2 + 2 * u1 * p + (p ** 2 + q ** 2) * (u0 - us)) / delta
Bu = (a * (a - 2 * p) * (u0 - us) - (u2 + 2 * u1 * p)) / delta
Cu = (u2 * (a - p) + u1 * (a ** 2 - p ** 2 + q ** 2) + a * (a * p - p ** 2 + q ** 2) * (u0 - us)) / delta

Av = (v2 + 2 * v1 * p + (p ** 2 + q ** 2) * (v0 - vs)) / delta
Bv = (a * (a - 2 * p) * (v0 - vs) - (v2 + 2 * v1 * p)) / delta
Cv = (v2 * (a - p) + v1 * (a ** 2 - p ** 2 + q ** 2) + a * (a * p - p ** 2 + q ** 2) * (v0 - vs)) / delta

Aw = (w2 + 2 * w1 * p + (p ** 2 + q ** 2) * (w0 - ws)) / delta
Bw = (a * (a - 2 * p) * (w0 - ws) - (w2 + 2 * w1 * p)) / delta
Cw = (w2 * (a - p) + w1 * (a ** 2 - p ** 2 + q ** 2) + a * (a * p - p ** 2 + q ** 2) * (w0 - ws)) / delta

u = lambda t: Au * np.exp(- a * t) + (Bu * np.cos(q * t) + Cu / q * np.sin(q * t)) * np.exp(- p * t) + us
v = lambda t: Av * np.exp(- a * t) + (Bv * np.cos(q * t) + Cv / q * np.sin(q * t)) * np.exp(- p * t) + vs
w = lambda t: Aw * np.exp(- a * t) + (Bw * np.cos(q * t) + Cw / q * np.sin(q * t)) * np.exp(- p * t) + ws

print(R ** 2 + Q ** 3)
print(gamma ** 2 * Delta ** 4 / 54 - gamma ** 2 * Omega ** 4 / 432 - 5 * gamma ** 2 * Delta ** 2 * Omega ** 2 / 108 + Delta ** 2 * gamma ** 4 / 432
      + ((Omega ** 2 + Delta ** 2) / 3) ** 3)

print(Splus + Sminus)

sigma_minus = lambda t: u(t) + 1j * v(t)
sigma_plus = lambda t: u(t) - 1j * v(t)
sigma_z = lambda t: - w(t)

Y = np.sqrt(2) * Omega / gamma
delta = np.emath.sqrt((gamma / 4) ** 2 - Omega ** 2)

plt.figure()
plt.plot(times, np.real(result.expect[0]))
plt.plot(times, np.imag(result.expect[0]))
plt.plot(times, np.real(sigma_minus(times)), '--')
plt.plot(times, np.imag(sigma_minus(times)), '--')
plt.show()

dudt = lambda t: -a * Au * np.exp(-a*t) - p * (Bu * np.cos(q * t) + Cu / q * np.sin(q * t)) * np.exp(-p * t) + (Cu * np.cos(q * t) - Bu * q * np.sin(q * t)) * np.exp(- p * t)
dvdt = lambda t: -a * Av * np.exp(-a*t) - p * (Bv * np.cos(q * t) + Cv / q * np.sin(q * t)) * np.exp(-p * t) + (Cv * np.cos(q * t) - Bv * q * np.sin(q * t)) * np.exp(- p * t)

f = lambda t: u(t) * dudt(t) + v(t) * dvdt(t)

x0 = 2.5 * np.pi / np.sqrt(Omega ** 2 + Delta ** 2 - (gamma / 4) ** 2)
res = root_scalar(f, x0 = x0)
print(res.converged, res.root, x0)

plt.figure()
plt.plot(times, result.expect[0] * np.conjugate(result.expect[0]))
plt.plot(times, sigma_minus(times) * np.conjugate(sigma_minus(times)), '--')
#plt.plot(times, u(times) ** 2 + v(times) ** 2, '--')
plt.plot(times, f(times))
plt.plot([res.root, res.root], [0, 0.2])
plt.show()

plt.figure()
plt.plot(times, np.real(result.expect[1]))
plt.plot(times, np.imag(result.expect[1]))
plt.plot(times, np.real(sigma_plus(times)), '--')
plt.plot(times, np.imag(sigma_plus(times)), '--')
plt.show()

plt.figure()
plt.plot(times, np.real(result.expect[2]))
plt.plot(times, np.imag(result.expect[2]))
plt.plot(times, np.real(sigma_z(times)), '--')
plt.plot(times, np.imag(sigma_z(times)), '--')
plt.show()

I = np.identity(2)
sigmax = np.array([[0, 1], [1, 0]])
sigmay = np.array([[0, -1j], [1j, 0]])
sigmaz = np.array([[1, 0], [0, -1]])

purities = np.zeros(nT)
for i, t in enumerate(times):
    purities[i] = result.states[i].purity()

purity_t = 0.5 + 2 * u(times) ** 2 + 2 * v(times) ** 2 + w(times) ** 2 / 2

plt.figure()
plt.plot(times, purities)
plt.plot(times, purity_t, '--')
plt.plot([res.root, res.root], [0, 1])
plt.show()
