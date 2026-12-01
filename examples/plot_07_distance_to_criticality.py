"""
Distance to criticality of a time series (d2)
=============================================

Sooter et al. (2026) define the distance to criticality of a time series
from the autoregressive (AR) model that best fits it:
:func:`edgeofpy.d_beta` fits an AR model of order n, then
measures how distinguishable it is from the nearest critical AR model of the
same order. The distance, d2, is a Kullback-Leibler divergence rate, in bits
per time step: how fast evidence accumulates, per time step of data, that the
series does not come from a critical model. A random walk, which is
scale-invariant, has d2 = 0.

Unlike avalanche exponents, d2 needs only one time series (e.g. a population
spike count), and can be computed in short windows to follow changes over
time. This example checks it on a model with a known answer, applies it to
a branching network tuned through its critical point, and tracks a change of
state with a sliding window.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import lfilter

import edgeofpy as eop

# %%
# A model with a known answer
# ---------------------------
# For an AR(1) model x(t) = a x(t-1) + noise, the only critical model of
# order 1 is the random walk (a = 1), and d2 = 1/2 ln(2 / (1 + a)) nats.
# We simulate series of 50,000 steps and compare.

rng = np.random.default_rng(0)
a_values = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
d_est = [eop.d_beta(
    lfilter([1], [1, -a], rng.standard_normal(50_000)), order=1)['d']
    for a in a_values]
d_true = [0.5 * np.log(2 / (1 + a)) / np.log(2) for a in a_values]

fig, ax = plt.subplots(figsize=(5, 3.5))
ax.plot(a_values, d_true, 'k-', lw=1, label='exact')
ax.plot(a_values, d_est, 'o', label='estimated, 50,000 steps')
ax.set(xlabel='AR(1) coefficient a', ylabel='d2 (bits per time step)',
       title='AR(1): distance to the random walk')
ax.legend()
fig.tight_layout()

# %%
# A branching network tuned through its critical point
# ----------------------------------------------------
# We sum the activity of a branching network of 1,000 units (as in the
# previous examples) over all units, and compute d2 with an AR model of
# order 10 fitted by maximum likelihood, which also gives an error bar.

sigmas = [0.8, 0.9, 0.95, 0.98, 1.0, 1.02, 1.05, 1.075, 1.1]
res = []
for sigma in sigmas:
    activity = eop.models.branching_network(n_units=1000, sigma=sigma,
                                            n_steps=100_000, n_channels=32,
                                            rand_seed=1)
    population = activity.sum(axis=0)
    res.append(eop.d_beta(population, order=10,
                          method='mle'))
    print(f"sigma = {sigma:5.3f}: d2 = {res[-1]['d']:.4f} "
          f"+/- {res[-1]['d_se']:.4f} bits per step")

fig, ax = plt.subplots(figsize=(5, 3.5))
ax.errorbar(sigmas, [r['d'] for r in res], [r['d_se'] for r in res],
            fmt='o-', capsize=2)
ax.axvline(1, color='0.6', lw=1, zorder=0)
ax.set(xlabel='branching parameter sigma', ylabel='d2 (bits per step)',
       title='d2 across the transition')
fig.tight_layout()

# %%
# d2 falls as sigma approaches 1 and is lowest around sigma = 1.05, then
# rises again. In this finite network with refractory units, activity becomes
# self-sustained slightly above sigma = 1, where the susceptibility and the
# Fano factor peak (see the example on tuning through criticality): d2
# tracks the effective transition of the network.
#
# Following changes over time
# ---------------------------
# Because it needs only an AR fit, d2 can be computed in short windows. Here
# the network switches from sigma = 0.9 to sigma = 1.0 halfway through, and
# d2 is computed in windows of 10,000 steps, every 2,500 steps.

first = eop.models.branching_network(n_units=1000, sigma=0.9,
                                     n_steps=60_000, n_channels=32,
                                     rand_seed=2).sum(axis=0)
second = eop.models.branching_network(n_units=1000, sigma=1.0,
                                      n_steps=60_000, n_channels=32,
                                      rand_seed=3).sum(axis=0)
series = np.concatenate([first, second]).astype(float)
win, step = 10_000, 2_500
starts = np.arange(0, series.size - win + 1, step)
windows = [eop.d_beta(series[s:s + win], order=10,
                      method='mle') for s in starts]

fig, ax = plt.subplots(figsize=(7, 3))
centers = starts + win / 2
d = np.array([w['d'] for w in windows])
se = np.array([w['d_se'] for w in windows])
ax.fill_between(centers, d - se, d + se, color='0.8', label='+/- 1 SD')
ax.plot(centers, d, 'k-', label='d2')
ax.axvline(first.size, color='C3', ls='--', label='sigma: 0.9 -> 1.0')
ax.set(xlabel='time step (window center)', ylabel='d2 (bits per step)',
       title='Sliding-window d2')
ax.legend(loc='lower left')
fig.tight_layout()

# %%
# Practical notes
# ---------------
# - d2 depends on the AR model order and, for counts, on the time bin: an AR
#   model of order n with bins of length b "sees" n x b time steps into the
#   past. Compare values computed with the same settings.
# - The measure assumes that an AR model describes the series well; very
#   bursty series, which an AR model fits poorly, overestimate the distance
#   (Sooter et al., 2026).
# - d2 is in bits per time step by default, as defined by Sooter et al.
#   (2026); ``base=np.e`` gives nats.
#
# References
# ----------
# - Sooter et al. (2026) PNAS 123(44), e2526984123.
