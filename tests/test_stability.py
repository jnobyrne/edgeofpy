"""Tests for the distance to instability (lambda_max)."""

import warnings

import numpy as np
import pytest

import edgeofpy as eop
from edgeofpy import models
from helpers import linear_network


# ---------------------------------------------------------------- lambda_max

@pytest.mark.slow
def test_lambda_max_tracks_true_value():
    # regression: the old estimate was ~0.88 whatever the true value
    estimates, truths = [], []
    for g in (0.3, 0.6, 0.9):
        x, lam = linear_network(g, 100, 60_000, np.random.default_rng(0))
        estimates.append(eop.lambda_max(x, s_freq=100, N=100,
                                        trial_len_sec=2)[0])
        truths.append(lam)
    assert estimates[0] < estimates[1] < estimates[2]
    assert estimates[1] == pytest.approx(truths[1], abs=0.1)


@pytest.mark.parametrize('rho', [0.3, 0.5])
def test_lambda_max_bias_correction(rho):
    # without correction, sampling noise of the covariances biased the
    # estimate upward (0.57 for a true 0.3, with 100 trials)
    x, _ = models.linear_network(n_units=100, spectral_radius=rho,
                                 n_steps=100_000, rand_seed=0)
    raw = eop.lambda_max(x, s_freq=100, N=100, bias_correction=False)[0]
    corrected = eop.lambda_max(x, s_freq=100, N=100)[0]
    assert corrected == pytest.approx(rho, abs=0.05)
    assert raw > corrected + 0.1


def test_lambda_max_independent_units_is_zero(rng):
    # no interactions: the corrected dispersion vanishes (up to noise)
    lam = eop.lambda_max(rng.standard_normal((20, 50_000)), s_freq=100, N=20,
                         trial_len_sec=1)[0]
    assert lam < 0.2


def test_lambda_max_does_not_modify_input(rng):
    # regression: the input array was modified in place
    data = rng.standard_normal((5, 3000))
    original = data.copy()
    eop.lambda_max(data, s_freq=100, N=50, trial_len_sec=1)
    np.testing.assert_array_equal(data, original)


def test_lambda_max_integer_events(rng):
    # regression: integer (event count) data raised a casting error
    lam, norm_var, c = eop.lambda_max(rng.poisson(1, (5, 5000)), 100, 100, 5)
    assert 0 <= lam <= 1
    assert c.shape == (5, 5)


@pytest.mark.parametrize('shape, trial_len_sec', [
    ((1, 5000), 5),   # a single site
    ((5, 300), 5),    # fewer than two trials
    ((5, 5000), 0.001),  # trial shorter than one sample
])
def test_lambda_max_invalid_input(rng, shape, trial_len_sec):
    with pytest.raises(ValueError):
        eop.lambda_max(rng.standard_normal(shape), 100, 100, trial_len_sec)


def test_lambda_max_old_location_warns():
    # moved from edgeofpy.chaos in 0.3.0; the old import still works
    from edgeofpy import stability
    with pytest.warns(DeprecationWarning, match='edgeofpy.stability'):
        from edgeofpy.chaos import lambda_max
    assert lambda_max is stability.lambda_max is eop.lambda_max
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        from edgeofpy.stability import lambda_max as lm  # noqa: F401
    from edgeofpy import chaos
    with pytest.raises(AttributeError):
        chaos.no_such_function


# ---------------------------------------------------- distance to criticality

from scipy.signal import lfilter  # noqa: E402

from edgeofpy import stability  # noqa: E402


def ar_series(phi, n, rng):
    return lfilter([1.0], np.r_[1.0, -np.asarray(phi, float)],
                   rng.standard_normal(n))


@pytest.mark.parametrize('a', [0.0, 0.5, 0.9])
def test_d2_ar1_analytic(rng, a):
    # AR(1): the only critical kernel is phi = 1, and the optimal noise
    # gives d2 = 1/2 ln(2 / (1 + a)) nats
    res = eop.d_beta(ar_series([a], 200_000, rng), 1,
                     base=np.e)
    assert res['d'] == pytest.approx(0.5 * np.log(2 / (1 + a)), abs=0.004)
    np.testing.assert_allclose(res['phi_critical'], [1.0])


def test_d2_random_walk_is_zero(rng):
    res = eop.d_beta(np.cumsum(rng.standard_normal(50_000)),
                     4)
    assert res['d'] < 1e-3


def test_d2_bits_and_nats(rng):
    x = ar_series([0.7, 0.1], 20_000, rng)
    bits = eop.d_beta(x, 2)['d']
    nats = eop.d_beta(x, 2, base=np.e)['d']
    assert bits == pytest.approx(nats / np.log(2), rel=1e-6)


@pytest.mark.parametrize('phi_a', [[0.5, 0.3], [1.2, -0.5], [-0.9, -0.5]])
def test_nearest_critical_matches_brute_force(phi_a):
    # AR(2) critical kernels: (p, 1 - p), admissible for |1 - p| <= 1
    phi_a = np.array(phi_a)
    w = stability._grid()
    brute = min(stability._optimal_sigma_kl(phi_a, np.array([p, 1 - p]), w)[0]
                for p in np.linspace(-1, 3, 4001)
                if stability._min_root_modulus(np.array([p, 1 - p])) >= 0.99)
    _, d = stability._nearest_critical(phi_a, 2, 1e-2, w)
    assert d == pytest.approx(brute, abs=1e-5)


def test_d_beta_increases_with_beta(rng):
    x = np.cumsum(rng.standard_normal(30_000)) * 0.02 \
        + rng.standard_normal(30_000)
    d = [eop.d_beta(x, 6, beta=b)['d'] for b in (2, 4, 6)]
    assert d[0] <= d[1] <= d[2]


def test_ar_kl_rate_properties():
    assert eop.ar_kl_rate([0.5, 0.2], 1.0, [0.5, 0.2], 1.0) == 0
    j_ab = eop.ar_kl_rate([0.5], 1.0, [0.9], 2.0)
    j_ba = eop.ar_kl_rate([0.9], 2.0, [0.5], 1.0)
    assert j_ab > 0 and j_ba > 0 and j_ab != pytest.approx(j_ba)
    # AR(1) a against the random walk with the optimal noise (sigma**2 =
    # 2 / (1 + a)), in nats: 1/2 ln(2 / (1 + a))
    a = 0.5
    j = eop.ar_kl_rate([a], 1.0, [1.0], np.sqrt(2 / (1 + a)), base=np.e)
    assert j == pytest.approx(0.5 * np.log(2 / (1 + a)), abs=1e-3)


@pytest.mark.parametrize('method', ['yule-walker', 'mle'])
def test_fit_ar_recovers_kernel(rng, method):
    phi = [0.6, -0.2, 0.1]
    fit = eop.fit_ar(ar_series(phi, 100_000, rng) + 5.0, 3, method=method)
    np.testing.assert_allclose(fit['phi'], phi, atol=0.02)
    assert fit['sigma'] == pytest.approx(1.0, abs=0.02)
    if method == 'mle':
        assert fit['hessian'].shape == (3, 3)
        assert np.all(np.linalg.eigvalsh(fit['hessian']) < 0)
    else:
        assert fit['hessian'] is None


def test_fit_ar_segments(rng):
    segs = [ar_series([0.8], 5000, rng) + k for k in range(4)]
    pooled = eop.fit_ar(segs, 1)['phi'][0]
    assert pooled == pytest.approx(0.8, abs=0.03)
    # joining segments with different means would bias the kernel upward
    assert eop.fit_ar(np.concatenate(segs), 1)['phi'][0] > pooled


def test_d2_error_bar_matches_spread():
    rng = np.random.default_rng(3)
    phi = [0.6, 0.2, 0.1]
    res = [eop.d_beta(ar_series(phi, 6000, rng), 3,
                      method='mle') for _ in range(20)]
    spread = np.std([r['d'] for r in res])
    assert np.mean([r['d_se'] for r in res]) == pytest.approx(spread,
                                                              rel=0.5)


@pytest.mark.parametrize('kwargs', [dict(order=0), dict(beta=3),
                                    dict(beta=8), dict(method='ols')])
def test_d2_invalid_arguments(rng, kwargs):
    args = dict(order=3)
    args.update(kwargs)
    with pytest.raises(ValueError):
        eop.d_beta(rng.standard_normal(1000), **args)
    with pytest.raises(ValueError):
        eop.fit_ar(rng.standard_normal((2, 100)), 2)


def random_stationary_kernel(order, rng):
    """AR kernel whose characteristic roots all lie outside the unit circle."""
    roots = []
    while len(roots) < order:
        r, th = rng.uniform(1.05, 3), rng.uniform(0, np.pi)
        if len(roots) <= order - 2 and rng.random() < 0.5:
            roots += [r * np.exp(1j * th), r * np.exp(-1j * th)]
        else:
            roots.append(r * rng.choice([-1, 1]))
    poly = np.real(np.poly(roots))
    return -(poly / poly[-1])[::-1][1:]


@pytest.mark.parametrize('order, beta', [(3, 2), (5, 2), (5, 4), (8, 6)])
def test_closed_form_minimum_is_admissible(rng, order, beta):
    # the shortcut in _nearest_critical relies on this: the minimum of the
    # quadratic never has a root inside the unit circle, also for a
    # non-stationary fitted model
    w = stability._grid()
    for _ in range(20):
        phi = random_stationary_kernel(order, rng)
        for phi_a in (phi, phi * 1.3):
            phi_c, d = stability._nearest_critical(phi_a, beta, 1e-2, w)
            # the root at z = 1 has multiplicity beta / 2; numerical root
            # finding resolves a multiple root only to ~1e-16 ** (2 / beta)
            assert stability._min_root_modulus(phi_c) >= 1 - 1e-4
            M, e = stability._critical_constraints(order, beta)
            np.testing.assert_allclose(M @ phi_c, e, atol=1e-8)
            assert d >= 0


def test_d4_matches_brute_force(rng):
    # AR(3), beta = 4: the critical set is a line
    w = stability._grid()
    M, e = stability._critical_constraints(3, 4)
    phi0 = np.linalg.lstsq(M, e, rcond=None)[0]
    direction = np.linalg.svd(M)[2][-1]
    for _ in range(5):
        phi_a = random_stationary_kernel(3, rng)
        brute = min(
            stability._optimal_sigma_kl(phi_a, phi0 + s * direction, w)[0]
            for s in np.linspace(-6, 6, 12001)
            if stability._min_root_modulus(phi0 + s * direction) >= 0.99)
        assert stability._nearest_critical(phi_a, 4, 1e-2, w)[1] == \
            pytest.approx(brute, abs=1e-6)


def test_d_beta_consistent_with_ar_kl_rate(rng):
    res = eop.d_beta(ar_series([0.7, 0.15], 20_000, rng), 2)
    j = eop.ar_kl_rate(res['phi'], res['sigma'], res['phi_critical'],
                       res['sigma_critical'])
    assert j == pytest.approx(res['d'], rel=1e-9)
    # the critical noise level is optimal: any other is farther
    for f in (0.9, 1.1):
        assert eop.ar_kl_rate(res['phi'], res['sigma'], res['phi_critical'],
                              f * res['sigma_critical']) > res['d']


def test_d_beta_invariant_to_scale_and_offset(rng):
    x = ar_series([0.8, -0.1], 10_000, rng)
    d = eop.d_beta(x, 2)['d']
    assert eop.d_beta(3.7 * x + 120, 2)['d'] == pytest.approx(d, rel=1e-9)


def test_d_beta_segments(rng):
    x = ar_series([0.6], 5000, rng)
    assert eop.d_beta([x], 1)['d'] == pytest.approx(eop.d_beta(x, 1)['d'])
    res = eop.d_beta([x[:2500], x[2500:] + 3], 1, method='mle')
    assert res['d_se'] > 0
    assert eop.fit_ar([x[:2500], x[2500:]], 1, method='mle')[
        'hessian'].shape == (1, 1)


@pytest.mark.parametrize('bad', [np.ones(100), np.r_[np.zeros(50), np.nan],
                                 np.array([])])
def test_d_beta_invalid_data(bad):
    with pytest.raises(ValueError):
        eop.d_beta(bad, 2)
