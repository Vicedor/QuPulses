import numpy as np
from scipy.optimize import root


class AnalyticalSolution:
    def __init__(self, gamma = 1):
        self.gamma = gamma

        # Analytical solutions from Noh and Jhe
        self.gamma_t = gamma / 2

        Q = lambda Delta, Omega: (Delta**2 + Omega**2) / 3 - (self.gamma_t - gamma) ** 2 / 9
        R = lambda Delta, Omega: (self.gamma_t - gamma) / 54 * (9 * (2 * Delta ** 2 - Omega ** 2)
                                                                + 2 * (self.gamma_t - gamma) ** 2)
        Splus = lambda Delta, Omega: np.cbrt(R(Delta, Omega) + np.sqrt(R(Delta, Omega)**2 + Q(Delta, Omega)**3))
        Sminus = lambda Delta, Omega: np.cbrt(R(Delta, Omega) - np.sqrt(R(Delta, Omega)**2 + Q(Delta, Omega)**3))

        alpha = (2 * self.gamma_t + gamma) / 3
        self.a = lambda Delta, Omega: alpha - (Splus(Delta, Omega) + Sminus(Delta, Omega))
        self.p = lambda Delta, Omega: alpha + (Splus(Delta, Omega) + Sminus(Delta, Omega)) / 2
        self.q = lambda Delta, Omega: np.sqrt(3) / 2 * (Splus(Delta, Omega) - Sminus(Delta, Omega))

        self.delta = lambda Delta, Omega: (self.a(Delta, Omega) - self.p(Delta, Omega)) ** 2 + self.q(Delta, Omega) ** 2

        self.ws = lambda Delta, Omega: ((Delta ** 2 + self.gamma_t ** 2) /
                                        (Delta ** 2 + self.gamma_t * (self.gamma_t + Omega ** 2 / self.gamma)))

    def _get_coefs(self, f0, f1, f2, fs):
        A = lambda Delta, Omega: ((f2(Delta, Omega) + 2 * f1(Delta, Omega) * self.p(Delta, Omega)
                                   + (self.p(Delta, Omega) ** 2 + self.q(Delta, Omega) ** 2)
                                   * (f0(Delta, Omega) - fs(Delta, Omega)))
                                   / self.delta(Delta, Omega))

        B = lambda Delta, Omega: ((self.a(Delta, Omega) * (self.a(Delta, Omega) - 2 * self.p(Delta, Omega))
                                  * (f0(Delta, Omega) - fs(Delta, Omega))
                                   - (f2(Delta, Omega) + 2 * f1(Delta, Omega) * self.p(Delta, Omega)))
                                  / self.delta(Delta, Omega))

        C = lambda Delta, Omega: (f2(Delta, Omega) * (self.a(Delta, Omega) - self.p(Delta, Omega))
                                   + f1(Delta, Omega) * (self.a(Delta, Omega) ** 2 - self.p(Delta, Omega) ** 2
                                                         + self.q(Delta, Omega) ** 2)
                                   + self.a(Delta, Omega) * (self.a(Delta, Omega) * self.p(Delta, Omega)
                                                             - self.p(Delta, Omega) ** 2 + self.q(Delta, Omega) ** 2)
                                  * (f0(Delta, Omega) - fs(Delta, Omega))) / self.delta(Delta, Omega)

        return A, B, C

    def _f(self, f0, f1, f2, fs):
        A, B, C = self._get_coefs(f0, f1, f2, fs)

        return lambda t, Delta, Omega: (A(Delta, Omega) * np.exp(- self.a(Delta, Omega) * t)
                                     + (B(Delta, Omega) * np.cos(self.q(Delta, Omega) * t)
                                        + C(Delta, Omega) / self.q(Delta, Omega) * np.sin(self.q(Delta, Omega) * t))
                                     * np.exp(- self.p(Delta, Omega) * t) + fs(Delta, Omega))

    def _dfdt(self, f0, f1, f2, fs):
        A, B, C = self._get_coefs(f0, f1, f2, fs)
        return lambda t, Delta, Omega: (-self.a(Delta, Omega) * A(Delta, Omega) * np.exp(-self.a(Delta, Omega)*t)
                                        - self.p(Delta, Omega) * (B(Delta, Omega) * np.cos(self.q(Delta, Omega) * t)
                                                             + C(Delta, Omega) / self.q(Delta, Omega)
                                                                  * np.sin(self.q(Delta, Omega) * t))
                                        * np.exp(-self.p(Delta, Omega) * t)
                                        + (C(Delta, Omega) * np.cos(self.q(Delta, Omega) * t)
                                           - B(Delta, Omega) * self.q(Delta, Omega) * np.sin(self.q(Delta, Omega) * t))
                                        * np.exp(-self.p(Delta, Omega) * t))


    def u(self, u0 = None, u1 = None, u2 = None, us = None):
        if u0 is None:
            u0 = lambda Delta, Omega: 0
        if u1 is None:
            u1 = lambda Delta, Omega: 0
        if u2 is None:
            u2 = lambda Delta, Omega: Delta * Omega / 2
        if us is None:
            us = lambda Delta, Omega: Delta * Omega / 2 / (Delta ** 2 + self.gamma_t
                                                           * (self.gamma_t + Omega**2 / self.gamma))

        return self._f(f0=u0, f1=u1, f2=u2, fs=us)

    def v(self, v0=None, v1=None, v2=None, vs=None):
        if v0 is None:
            v0 = lambda Delta, Omega: 0
        if v1 is None:
            v1 = lambda Delta, Omega: Omega / 2
        if v2 is None:
            v2 = lambda Delta, Omega: - self.gamma_t * Omega / 2
        if vs is None:
            vs = lambda Delta, Omega: self.gamma_t * Omega / 2 / (Delta ** 2 + self.gamma_t * (self.gamma_t
                                                                                               + Omega**2 / self.gamma))

        return self._f(f0=v0, f1=v1, f2=v2, fs=vs)

    def w(self, w0=None, w1=None, w2=None, ws=None):
        if w0 is None:
            w0 = lambda Delta, Omega: 1
        if w1 is None:
            w1 = lambda Delta, Omega: 0
        if w2 is None:
            w2 = lambda Delta, Omega: - Omega ** 2
        if ws is None:
            ws = self.ws

        return self._f(f0=w0, f1=w1, f2=w2, fs=ws)

    def dudt(self, u0=None, u1=None, u2=None, us=None):
        if u0 is None:
            u0 = lambda Delta, Omega: 0
        if u1 is None:
            u1 = lambda Delta, Omega: 0
        if u2 is None:
            u2 = lambda Delta, Omega: Delta * Omega / 2
        if us is None:
            us = lambda Delta, Omega: Delta * Omega / 2 / (Delta ** 2 + self.gamma_t
                                                           * (self.gamma_t + Omega ** 2 / self.gamma))

        return self._dfdt(f0=u0, f1=u1, f2=u2, fs=us)

    def dvdt(self, v0=None, v1=None, v2=None, vs=None):
        if v0 is None:
            v0 = lambda Delta, Omega: 0
        if v1 is None:
            v1 = lambda Delta, Omega: Omega / 2
        if v2 is None:
            v2 = lambda Delta, Omega: - self.gamma_t * Omega / 2
        if vs is None:
            vs = lambda Delta, Omega: self.gamma_t * Omega / 2 / (Delta ** 2 + self.gamma_t * (self.gamma_t
                                                                                               + Omega ** 2 / self.gamma))

        return self._dfdt(f0=v0, f1=v1, f2=v2, fs=vs)

    def dwdt(self, w0=None, w1=None, w2=None, ws=None):
        if w0 is None:
            w0 = lambda Delta, Omega: 1
        if w1 is None:
            w1 = lambda Delta, Omega: 0
        if w2 is None:
            w2 = lambda Delta, Omega: - Omega ** 2
        if ws is None:
            ws = self.ws

        return self._dfdt(f0=w0, f1=w1, f2=w2, fs=ws)

    def LdagL(self, Delta, Omega):
        return lambda t: 0.5 * (1 - self.w()(t, Delta, Omega))

    def find_first_period(self, Delta, Omega):
        f1 = lambda t: self.LdagL(Delta, Omega)(t) - 0.5 * (1 - self.ws(Delta, Omega))
        x0 = 2.5 * np.pi / np.sqrt(np.abs(Omega ** 2 + Delta ** 2 - (self.gamma / 4) ** 2))
        return root(f1, x0 = x0)

    #def find_peak_of_LdagL(self, Delta, Omega):
    #    f1 = lambda t: (self.u(t, Delta, Omega) * self.dudt(t, Delta, Omega)
    #                    + self.v(t, Delta, Omega) * self.dvdt(t, Delta, Omega))
    #    x0 = 2.5 * np.pi / np.sqrt(np.abs(Omega ** 2 + Delta ** 2 - (self.gamma / 4) ** 2))
    #    return root(f1, x0 = x0)

    def find_peak_of_LdagL(self, Delta, Omega):
        f1 = lambda t: - 0.5 * self.dwdt()(t, Delta, Omega)
        x0 = 3 * np.pi / np.sqrt(np.abs(Omega ** 2 + Delta ** 2 - (self.gamma / 4) ** 2))
        return root(f1, x0 = x0)

    def find_first_peak(self, Delta, Omega):
        f1 = lambda t: - 0.5 * self.dwdt()(t, Delta, Omega)
        x0 = 1 * np.pi / np.sqrt(np.abs(Omega ** 2 + Delta ** 2 - (self.gamma / 4) ** 2))
        return root(f1, x0 = x0)

    def find_first_valley(self, Delta, Omega):
        f1 = lambda t: - 0.5 * self.dwdt()(t, Delta, Omega)
        x0 = 2 * np.pi / np.sqrt(np.abs(Omega ** 2 + Delta ** 2 - (self.gamma / 4) ** 2))
        return root(f1, x0 = x0)

    def purity(self, Deltas, Omegas):
        return lambda t: (0.5 + 2 * self.u()(t, Deltas, Omegas) ** 2 + 2 * self.v()(t, Deltas, Omegas) ** 2
                        + self.w()(t, Deltas, Omegas) ** 2  / 2)

    def find_peak_of_purity(self, Deltas, Omegas):
        f2 = lambda t: (self.u()(t, Deltas, Omegas) * self.dudt()(t, Deltas, Omegas)
                        + self.v()(t, Deltas, Omegas) * self.dvdt()(t, Deltas, Omegas)
                        + self.w()(t, Deltas, Omegas) * self.dwdt()(t, Deltas, Omegas) / 4)
        x0 = 2.45 * np.pi / np.sqrt(np.abs(Omegas ** 2 + Deltas ** 2 - (self.gamma / 4) ** 2))
        return root(f2, x0 = x0)
