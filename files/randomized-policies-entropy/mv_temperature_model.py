"""Optimal positions and discounted wealth in the one-stock mean–variance model.

Based on Wang & Zhou, Mathematical Finance (2020), doi:10.1111/mafi.12281.
The parameter choices and simulated paths here are illustrative. Run this file
with Python and NumPy to compare Monte Carlo estimates with exact moments.
"""

import math

import numpy as np


T = 1.0
X0 = 1.0
TARGET = 1.05
MU = 0.12
R = 0.02
SIGMA = 0.20
RHO = (MU - R) / SIGMA
W = X0 + (TARGET - X0) / (-math.expm1(-RHO**2 * T))
TEMPERATURES = (0.0, 0.01, 0.04)
N_STEPS = 252
PATH_SEED = 42
MC_SEED = 20261127


def policy_moments(t, x, temperature):
    """Conditional mean and variance of the discounted amount in the stock.

    At zero temperature the law is a point mass at the returned mean.
    """
    if temperature < 0:
        raise ValueError("Temperature must be nonnegative.")
    mean = (RHO / SIGMA) * (W - x)
    variance = temperature * math.exp(RHO**2 * (T - t)) / (2 * SIGMA**2)
    return mean, variance


def terminal_moments(temperature):
    """Exact continuous-time mean and variance of optimal terminal wealth."""
    if temperature < 0:
        raise ValueError("Temperature must be nonnegative.")
    classical_variance = (TARGET - X0)**2 / math.expm1(RHO**2 * T)
    return TARGET, classical_variance + temperature * T / 2


def _advance(t, wealth, temperatures, dt, brownian_increment):
    # Drift = rho*sigma*E[u]; variance rate = sigma^2*E[u^2].
    centered = W - wealth
    drift = RHO**2 * centered
    variance_rate = (RHO * centered)**2 + 0.5 * temperatures * math.exp(RHO**2 * (T - t))
    return wealth + drift * dt + np.sqrt(variance_rate) * brownian_increment


def sample_paths(seed=PATH_SEED, n_steps=N_STEPS):
    """Times and one coupled Euler path per temperature (shape 3 x (n+1)).

    All temperatures share the Brownian increments of the scalar relaxed
    wealth SDE. This choice couples wealth laws for illustration. It does
    not simulate three sampled trading rules on a particular stock tape.
    """
    if n_steps < 1:
        raise ValueError("The time grid must contain at least one interval.")
    times = np.linspace(0, T, n_steps + 1)
    dt = T / n_steps
    rng = np.random.default_rng(seed)
    increments = math.sqrt(dt) * rng.standard_normal(n_steps)
    temperatures = np.asarray(TEMPERATURES)
    paths = np.empty((len(temperatures), n_steps + 1))
    paths[:, 0] = X0
    for i, increment in enumerate(increments):
        paths[:, i + 1] = _advance(times[i], paths[:, i], temperatures, dt, increment)
    return times, paths


def terminal_samples(n_paths=100_000, n_steps=N_STEPS, seed=MC_SEED):
    """Euler terminal samples: independent replicates, paired temperatures.

    This second simulation has a seed independent of the displayed example.
    Only terminal wealth is retained, so memory does not grow with n_steps.
    """
    if n_paths < 2 or n_steps < 1:
        raise ValueError("Use at least two paths and one time interval.")
    rng = np.random.default_rng(seed)
    temperatures = np.asarray(TEMPERATURES)[:, None]
    wealth = np.full((len(TEMPERATURES), n_paths), X0)
    dt = T / n_steps
    for i in range(n_steps):
        increment = math.sqrt(dt) * rng.standard_normal(n_paths)
        wealth = _advance(i * dt, wealth, temperatures, dt, increment)
    return wealth


if __name__ == "__main__":
    print(f"w = {W:.8f}; displayed path seed = {PATH_SEED}; Euler intervals = {N_STEPS}")
    _, displayed_paths = sample_paths()
    samples = terminal_samples()
    print(f"Monte Carlo replicates = {samples.shape[1]:,}; independent-path seed = {MC_SEED}")
    sample_variances = samples.var(axis=1, ddof=1)
    print("lambda   mean(u0)    sd(u0)   displayed X_T   MC E[X_T]   exact mean   MC variance   exact variance")
    for temperature, path, values, variance in zip(TEMPERATURES, displayed_paths, samples, sample_variances):
        mean_u, variance_u = policy_moments(0, X0, temperature)
        mean_x, variance_x = terminal_moments(temperature)
        print(f"{temperature:6.3f}  {mean_u:9.6f}  {math.sqrt(variance_u):8.6f}"
              f"  {path[-1]:13.6f}  {values.mean():10.6f}  {mean_x:11.6f}"
              f"  {variance:12.6f}  {variance_x:14.6f}")
    print("\nExcess terminal variance relative to zero temperature:")
    for temperature, variance in zip(TEMPERATURES[1:], sample_variances[1:]):
        print(f"lambda={temperature:.3f}: MC {variance - sample_variances[0]:.6f},"
              f" continuous-time lambda*T/2 = {temperature * T / 2:.6f}")
