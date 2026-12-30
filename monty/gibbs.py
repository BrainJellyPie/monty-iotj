"""Gibbs chain of a normal distribution that is truncated by upper bounds."""

import numpy as np, numba as nb


@nb.njit(cache=True)
def gibbs(P, mu, hi, free, S, burn, seed):
    np.random.seed(seed)
    N = len(mu)
    x = np.minimum(mu, hi - 0.1)
    K = np.linalg.inv(P)
    M = np.zeros(N)
    C = np.zeros((N, N))
    B = np.zeros(N)
    n = 0
    q = 20
    bm = np.zeros((q, N))
    L = S // q
    for t in range(S + burn):
        for i in range(N):
            v = 1 / K[i, i]
            m = mu[i]
            for j in range(N):
                if j != i:
                    m -= v * K[i, j] * (x[j] - mu[j])
            s = np.sqrt(v)
            b = (hi[i] - m) / s
            while True:  # rejection from the tail or the bulk
                if b > -1:
                    z = np.random.normal()
                else:
                    a = -b
                    l = (a + np.sqrt(a * a + 4)) / 2
                    z = a - np.log(np.random.random()) / l
                    z = -z if np.random.random() < np.exp(-0.5 * (z - l) ** 2) else 1e9
                if z <= b:
                    break
            x[i] = m + s * z
        if t >= burn:
            M += x
            C += np.outer(x, x)
            n += 1
            bm[min((t - burn) // L, q - 1)] += x / L
    M /= n
    return M, C / n - np.outer(M, M), bm
