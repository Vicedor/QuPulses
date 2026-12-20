import numpy as np
import qutip as qt
import matplotlib.pyplot as plt


gamma = 1
Omega = 2
wA = 0.15

T = 10
nT = 1000
times = np.linspace(0, T, nT)

sigma = qt.destroy(2)
sigmaz = sigma.dag() @ sigma - sigma @ sigma.dag()
psi0 = qt.basis(2, 0)

H = lambda t, args: wA / 2 * sigmaz - Omega / 2 * (np.exp(- 1j * wA * t) * sigma.dag() + np.exp(1j * wA * t) * sigma)
L = gamma * sigma

e_ops = [sigma, sigma.dag(), sigmaz]

result: qt.solver.Result = qt.mesolve(H, psi0, times, c_ops=[L], e_ops=e_ops)


# Analytical solutions from Carmichael

Y = np.sqrt(2) * Omega / gamma
delta = np.emath.sqrt((gamma / 4) ** 2 - Omega ** 2)

e = lambda t: np.exp(-3*gamma*t/4)
sigma_minus = lambda t: (1j / np.sqrt(2) * Y / (1 + Y**2) * (1 - e(t) * (np.cosh(delta*t) + 3*gamma/(4*delta) * np.sinh(delta*t)))
                         + 1j * np.sqrt(2) * Y * e(t) * gamma / (4*delta) * np.sinh(delta*t)) * np.exp(-1j*wA*t)
sigma_plus = lambda t: - (1j / np.sqrt(2) * Y / (1 + Y**2) * (1 - e(t) * (np.cosh(delta*t) + 3*gamma/(4*delta) * np.sinh(delta*t)))
                         + 1j * np.sqrt(2) * Y * e(t) * gamma / (4*delta) * np.sinh(delta*t)) * np.exp(1j*wA*t)
sigma_z = lambda t: - 1/(1 + Y**2) * (1 + Y**2 * e(t) * (np.cosh(delta*t) + 3 * gamma / (4 * delta) * np.sinh(delta * t)))

plt.figure()
plt.plot(times, np.real(result.expect[0]))
plt.plot(times, np.imag(result.expect[0]))
plt.plot(times, np.real(sigma_minus(times)), '--')
plt.plot(times, np.imag(sigma_minus(times)), '--')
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
