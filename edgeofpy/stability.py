"""
Distance to instability: closeness of a network to the edge of linear
stability, from the covariances of many units (Dahmen et al., 2019), or
closeness of a single time series to criticality, from the autoregressive
model that best fits it (Sooter et al., 2026).
"""

import warnings

import numpy as np
import scipy.linalg
import scipy.optimize

from edgeofpy.utils import _sec_to_samples


def lambda_max(data, s_freq, N, trial_len_sec=10, bias_correction=True):
    """Estimate lambda_max, the largest eigenvalue of the effective
    connectivity, whose closeness to 1 marks the distance to the edge of
    stability. Assumes stationarity of the time series (best used on resting
    state data).

    Parameters
    ----------
    data : 2d array
        The input data, where the first dimension is the different sites, and
        the second dimension is observations through time. Can be (continuous)
        raw signal or (discrete) event signal.
    s_freq : int
        Sampling frequency.
    N : int
        Estimated number of units in the population.
    trial_len_sec : float
        Data will be segmented into trials of this length, in seconds.
    bias_correction : bool
        If True (default), the expected sampling variance of the covariance
        estimates, (c_ii c_jj + c_ij**2) / (n_trials - 1), is subtracted from
        the variance of the cross-covariances before applying the formula.
        Without it, lambda_max is biased upward, strongly so with few trials
        or low values of lambda_max.

    Returns
    -------
    lambda_max : float
        The closeness of this value to 1 marks the distance to the edge of
        stability: in a linear network, activity diverges above 1.
    norm_var : float
        The dispersion of the cross-covariances, i.e. the standard deviation
        of the off-diagonal elements of `c` (corrected for sampling variance
        if `bias_correction`) divided by the mean of its diagonal (the
        autocovariances).
    c : 2d array
        Covariance matrix (across trials) of the activity summed within each
        trial, e.g. spike count covariance. This is proportional to the
        integrated time-lagged covariance.

    Notes
    -----
    The estimate relies on the theory of Dahmen et al. (2019) for large
    networks with random connectivity, in which lambda_max is the radius of
    the bulk of the eigenvalue spectrum of the connectivity. On simulated
    linear networks of 100 units (`edgeofpy.models.linear_network`), the
    bias-corrected estimate matches the true value well up to about 0.7, but
    underestimates values close to 1 (e.g. about 0.9 for a true value of
    0.98), partly because in a finite network the largest eigenvalue lies
    beyond the bulk. The estimates preserve the order of the true values, so
    they are best used to compare conditions rather than as absolute
    distances to 1.

    The edge of stability is a different transition from the edge of chaos
    detected by the 0-1 test (`chaos_pipeline`), although the two coincide
    in some network models.

    .. versionchanged:: 0.2.0
       Bias correction for the finite number of trials, enabled by default.

    .. versionchanged:: 0.3.0
       Moved from ``edgeofpy.chaos`` to ``edgeofpy.stability``.

    References
    ----------
    Dahmen et al. (2019) PNAS 116(26), 13051-60.
    """
    data = np.asarray(data, dtype=float)
    n, T = data.shape
    if n < 2:
        raise ValueError('At least two sites (rows of data) are required.')
    trial_len = _sec_to_samples(trial_len_sec, s_freq, name='trial_len_sec')
    n_trials = T // trial_len
    if n_trials < 2:
        raise ValueError('The data must contain at least two trials of '
                         'length trial_len_sec.')
    # reshape data into n x trials x t (a copy: the input is not modified)
    x = data[:, :n_trials * trial_len].reshape(n, n_trials, trial_len)

    c = _integrated_timelag_cov(x)
    off_diag = ~np.eye(n, dtype=bool)
    c_mean = np.diag(c).mean()
    c_var = c[off_diag].var()
    if bias_correction:
        # expected sampling variance of the covariance estimates
        auto = np.diag(c)
        sampling_var = (np.outer(auto, auto)[off_diag]
                        + c[off_diag] ** 2) / (n_trials - 1)
        c_var = max(c_var - sampling_var.mean(), 0)

    norm_var = np.sqrt(c_var) / c_mean
    lambda_max = np.sqrt(1 - np.sqrt(1 / (1 + N * np.square(norm_var))))

    return lambda_max, norm_var, c


def _integrated_timelag_cov(x):
    """Utility function for obtaining the noise covariance.

    Computes the covariance, across trials, of the activity summed within
    each trial (e.g. spike counts). For trials of length L, this equals L
    times the time-lagged covariance integrated over lags -L < tau < L with
    triangular weights (L - |tau|) / L.

    Parameters
    ----------
    x : 3d array
        Data of shape n_sites x n_trials x trial_len.

    Returns
    -------
    c : 2d array
        n_sites x n_sites covariance matrix.
    """
    counts = x.sum(axis=2) # n_sites x n_trials
    c = np.cov(counts) # unbiased: normalized by n_trials - 1

    return c



# ------------------------------------------------- distance to criticality
# Sooter et al. (2026): the distance of a time series to criticality is the
# Kullback-Leibler divergence rate from the autoregressive (AR) model that
# best fits it to the nearest AR model in the basin of attraction of a
# critical (scale-invariant) fixed point of the temporal renormalization
# group. Implemented from the paper and its supplementary material.

_N_FREQ = 2 ** 14


def _segments(data):
    """List of 1d float arrays, each with its mean removed."""
    if isinstance(data, (list, tuple)):
        segs = [np.asarray(x, dtype=float).ravel() for x in data]
    else:
        x = np.asarray(data, dtype=float)
        if x.ndim != 1:
            raise ValueError('data must be a 1d array or a list of 1d '
                             'arrays (segments).')
        segs = [x]
    segs = [x for x in segs if x.size]
    if not segs:
        raise ValueError('data is empty.')
    if not all(np.all(np.isfinite(x)) for x in segs):
        raise ValueError('data must not contain NaN or infinite values.')
    segs = [x - x.mean() for x in segs]
    if not any(np.any(x) for x in segs):
        raise ValueError('data are constant: an AR model cannot be fitted.')
    return segs


def fit_ar(data, order, method='yule-walker'):
    """Fit an autoregressive model to a time series.

    The model is x(t) = phi_1 x(t-1) + ... + phi_n x(t-n) + noise, with
    Gaussian noise of standard deviation sigma, fitted to the series with its
    mean removed.

    Parameters
    ----------
    data : 1d array or list of 1d arrays
        Time series, e.g. a population spike count in time bins. A list is
        treated as separate segments of the same process (e.g. all the
        periods of one sleep stage): each segment has its mean removed, and
        the fit uses all of them without joining them.
    order : int
        Model order n.
    method : {'yule-walker', 'mle'}
        'yule-walker' (default) solves the Yule-Walker equations from the
        autocovariance, pooled over segments; the fitted model is always
        stationary. 'mle' maximizes the conditional likelihood (least
        squares), and also returns the Hessian of the log-likelihood, used
        for error bars in `d_beta`.

    Returns
    -------
    dict
        phi : 1d array
            History kernel (phi_1, ..., phi_n).
        sigma : float
            Standard deviation of the noise.
        hessian : 2d array or None
            Hessian of the log-likelihood with respect to phi at the
            maximum, with sigma at its maximum-likelihood value ('mle' only).
        n_samples : int
            Total number of samples.

    Notes
    -----
    .. versionadded:: 0.4.0

    References
    ----------
    - Sooter et al. (2026) PNAS 123(44), e2526984123.
    """
    order = int(order)
    if order < 1:
        raise ValueError('order must be at least 1.')
    segs = _segments(data)
    n_total = sum(x.size for x in segs)
    if n_total <= 2 * order:
        raise ValueError('Too few samples for this model order.')

    if method == 'yule-walker':
        acov = np.zeros(order + 1)
        for x in segs:
            for k in range(min(order, x.size - 1) + 1):
                acov[k] += np.dot(x[:x.size - k], x[k:])
        acov /= n_total
        phi = scipy.linalg.solve_toeplitz(acov[:order], acov[1:])
        sigma2 = acov[0] - np.dot(phi, acov[1:])
        return {'phi': phi, 'sigma': float(np.sqrt(max(sigma2, 0))),
                'hessian': None, 'n_samples': int(n_total)}

    if method != 'mle':
        raise ValueError("method must be 'yule-walker' or 'mle'.")
    # lagged design matrices, with zeros before the start of each segment
    X, y = [], []
    for x in segs:
        lagged = np.zeros((x.size, order))
        for k in range(1, order + 1):
            lagged[k:, k - 1] = x[:x.size - k]
        X.append(lagged)
        y.append(x)
    X, y = np.vstack(X), np.concatenate(y)
    phi = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ phi
    A = np.dot(resid, resid)
    B = X.T @ resid
    hessian = n_total * (2 * np.outer(B, B) / A ** 2 - (X.T @ X) / A)
    return {'phi': phi, 'sigma': float(np.sqrt(A / n_total)),
            'hessian': hessian, 'n_samples': int(n_total)}


_BASIS = {}


def _grid(n_freq=_N_FREQ):
    """Midpoints of (0, pi); the integrands below are even in omega."""
    return (np.arange(n_freq) + 0.5) * np.pi / n_freq


def _basis(order, omega):
    """exp(-i omega t), t = 1..order, cached for the default grid."""
    key = (order, omega.size)
    if key not in _BASIS:
        _BASIS[key] = np.exp(-1j * np.outer(omega, np.arange(1, order + 1)))
    return _BASIS[key]


def _transfer_sq(phi, omega):
    """|1 - sum_t phi_t exp(-i omega t)|**2 on a grid of frequencies."""
    phi = np.ravel(phi)
    if phi.size == 0:
        return np.ones_like(omega)
    return np.abs(1 - _basis(phi.size, omega) @ phi) ** 2


def ar_kl_rate(phi_a, sigma_a, phi_b, sigma_b, base=2):
    r"""Kullback-Leibler divergence rate between two autoregressive models.

    .. math::

       J(A \| B) = \frac{1}{4\pi} \int_{-\pi}^{\pi}
       \left[\ln \frac{g_A(\omega)}{g_B(\omega)}
       + \frac{g_B(\omega)}{g_A(\omega)} - 1\right] d\omega,
       \qquad g(\omega) = \frac{|1 - \tilde\phi(\omega)|^2}{(2\pi\sigma)^2}

    with :math:`\tilde\phi(\omega) = \sum_t \phi_t e^{-i\omega t}`
    (Sooter et al., 2026).

    Parameters
    ----------
    phi_a, phi_b : 1d array
        History kernels of models A and B (they may differ in length).
    sigma_a, sigma_b : float
        Noise standard deviations.
    base : float
        Base of the logarithm: 2 (default) gives bits per time step, as in
        the definition of Sooter et al. (2026); e gives nats.

    Returns
    -------
    float
        J(A || B), in bits (or nats) per time step. Not symmetric.

    Notes
    -----
    .. versionadded:: 0.4.0
    """
    w = _grid()
    ratio = ((sigma_a / sigma_b) ** 2 * _transfer_sq(np.ravel(phi_b), w)
             / _transfer_sq(np.ravel(phi_a), w))   # g_B / g_A
    nats = 0.5 * np.mean(ratio - np.log(ratio) - 1)
    return float(nats / np.log(base))


def _optimal_sigma_kl(phi_a, phi_b, w):
    """min over sigma_b of J(A || B), in nats, and the minimizing ratio."""
    r = _transfer_sq(phi_b, w) / _transfer_sq(phi_a, w)
    mean_r = np.mean(r)
    return 0.5 * (np.log(mean_r) - np.mean(np.log(r))), mean_r


def _critical_constraints(order, beta):
    """M phi = e for the affine set of AR(order) kernels whose g(omega)
    starts at omega**beta: a_0 = 1 and a_m = 0 for 1 <= m < beta / 2, with
    a_m = sum_t t**m phi_t."""
    t = np.arange(1, order + 1, dtype=float)
    k = beta // 2
    M = np.vstack([t ** m for m in range(k)])
    e = np.zeros(k)
    e[0] = 1.0
    return M, e


def _min_root_modulus(phi):
    """Smallest |root| of the characteristic polynomial sum phi_k z**k - 1."""
    coefs = np.concatenate([np.ravel(phi)[::-1], [-1.0]])
    coefs = np.trim_zeros(coefs, 'f')
    if len(coefs) < 2:
        return np.inf
    return float(np.min(np.abs(np.roots(coefs))))


def _nearest_critical(phi_a, beta, eps, w):
    """Kernel on the critical set minimizing the KL rate from phi_a.

    For a kernel B with no characteristic root inside the unit circle, the
    mean of ln |1 - phi_B~|**2 over frequencies is 0, so minimizing the KL
    rate (with the optimal noise) amounts to minimizing the mean of
    |1 - phi_B~|**2 / |1 - phi_A~|**2, a quadratic function of phi_B: its
    minimum on the affine critical set has a closed form.

    That minimum is always admissible. The critical conditions mean that
    1 - phi_B~(z) has a root of multiplicity beta / 2 at z = 1, so it
    factors as (1 - z)**(beta / 2) Q(z), and Q minimizes a one-step
    prediction error, for the spectrum |1 - z|**beta / |1 - phi_A~|**2: such
    prediction-error polynomials have no root inside the unit circle. The
    numerical search below is only a safeguard against rounding errors.
    """
    n = len(phi_a)
    M, e = _critical_constraints(n, beta)
    phi0 = np.linalg.lstsq(M, e, rcond=None)[0]
    N = scipy.linalg.null_space(M)               # n x (n - beta / 2)

    def kl(z):
        return _optimal_sigma_kl(phi_a, phi0 + N @ z, w)[0]

    if N.shape[1] == 0:                          # a single critical kernel
        return phi0, kl(np.zeros(0))
    cons = {'type': 'ineq',
            'fun': lambda z: _min_root_modulus(phi0 + N @ z) - (1 - eps)}

    # closed-form minimum of the quadratic, from the weighted autocovariance
    # c_k = mean of cos(k omega) / |1 - phi_A~|**2
    weight = 1 / _transfer_sq(phi_a, w)
    c = np.array([np.mean(np.cos(k * w) * weight) for k in range(n + 1)])
    C = scipy.linalg.toeplitz(c[:n])
    k = M.shape[0]
    kkt = np.block([[2 * C, M.T], [M, np.zeros((k, k))]])
    sol = np.linalg.solve(kkt, np.concatenate([2 * c[1:], e]))
    z_qp = N.T @ (sol[:n] - phi0)
    if cons['fun'](z_qp) >= 0:
        return phi0 + N @ z_qp, float(kl(z_qp))
    # start from the critical kernel closest to phi_a in Euclidean distance
    z0 = N.T @ (phi_a - phi0)
    best = None
    for start in (z0, np.zeros_like(z0)):
        if cons['fun'](start) < 0:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            res = scipy.optimize.minimize(kl, start, method='SLSQP',
                                          constraints=[cons],
                                          options={'maxiter': 500,
                                                   'ftol': 1e-12})
        if cons['fun'](res.x) >= -1e-9 and (best is None
                                             or res.fun < best.fun):
            best = res
    if best is None:
        # no feasible start: minimize the constraint violation first
        res = scipy.optimize.minimize(lambda z: -cons['fun'](z), z0,
                                      method='Nelder-Mead')
        best = scipy.optimize.minimize(kl, res.x, method='SLSQP',
                                       constraints=[cons])
    return phi0 + N @ best.x, float(kl(best.x))


def d_beta(data, order, beta=2, method='yule-walker', base=2, eps=1e-2):
    """Distance to criticality d_beta of a time series (Sooter et al., 2026).

    An autoregressive (AR) model of order n is fitted to the series
    (`fit_ar`), and d_beta is the smallest Kullback-Leibler divergence rate
    (`ar_kl_rate`) from this model to an AR model of the same order at
    criticality of type beta: a model whose inverse spectrum starts as
    omega**beta at low frequency, i.e. in the basin of attraction of a
    scale-invariant fixed point of the temporal renormalization group.
    d_2, the distance to the nearest of these fixed points, is the main
    measure; a random walk has d_2 = 0.

    Parameters
    ----------
    data : 1d array or list of 1d arrays
        Time series (e.g. a population spike count in time bins), or
        segments of one (see `fit_ar`).
    order : int
        AR model order n. d_beta depends on it and on the time bin: compare
        values obtained with the same settings.
    beta : int
        Even type of criticality, from 2 to 2n. Distances grow with beta.
    method : {'yule-walker', 'mle'}
        AR fitting method (see `fit_ar`). 'mle' also gives the uncertainty
        `d_se`.
    base : float
        Base of the logarithm: 2 (default) for bits per time step, as defined
        by Sooter et al. (2026); e for nats.
    eps : float
        Numerical tolerance on the modulus of the roots of the critical
        model's characteristic polynomial (at least 1 - eps), as in Sooter et
        al. (2026).

    Returns
    -------
    dict
        d : float
            Distance to criticality d_beta, in bits (or nats) per time step.
        d_se : float or None
            Approximate standard deviation of d from the curvature of the
            likelihood of the AR kernel ('mle' only).
        phi, sigma : 1d array, float
            Fitted AR model.
        phi_critical, sigma_critical : 1d array, float
            Nearest critical AR model.
        order, beta : int
            Model order and type of criticality used.

    Notes
    -----
    For a given critical kernel, the noise variance that minimizes the KL
    divergence rate has a closed form, so the minimization runs over the
    kernels only: over the affine set defined by sum_t t**m phi_t = 1 for
    m = 0 and 0 for 1 <= m < beta / 2, restricted to kernels whose
    characteristic polynomial has no root inside the unit circle (Sooter et
    al., 2026, Supplementary Material S2.2-S2.5).

    The KL divergence rate is defined with base-2 logarithms (bits per time
    step); the formulas of the supplementary material use natural
    logarithms. Use ``base=np.e`` for nats.

    Sooter et al. (2026) note that the measure suits time series that an AR
    model fits well; very bursty data overestimate the distance. With spike
    counts, d_beta depends strongly on the time bin and the model order.

    .. versionadded:: 0.4.0

    References
    ----------
    - Sooter et al. (2026) PNAS 123(44), e2526984123.
    """
    order = int(order)
    if beta < 2 or beta % 2 or beta > 2 * order:
        raise ValueError('beta must be an even number from 2 to 2 * order.')
    fit = fit_ar(data, order, method=method)
    w = _grid()

    phi_c, d_nats = _nearest_critical(fit['phi'], beta, eps, w)
    _, mean_r = _optimal_sigma_kl(fit['phi'], phi_c, w)
    d_se = None
    if method == 'mle':
        # gradient of d with respect to the fitted kernel; by the envelope
        # theorem, the nearest critical model can be held fixed
        h = 1e-6
        step = h * np.eye(order)
        grad = np.array([(_optimal_sigma_kl(fit['phi'] + step[j], phi_c, w)[0]
                          - _optimal_sigma_kl(fit['phi'] - step[j], phi_c,
                                              w)[0]) / (2 * h)
                         for j in range(order)])
        var = -grad @ np.linalg.solve(fit['hessian'], grad)
        d_se = float(np.sqrt(max(var, 0)) / np.log(base))
    return {'d': float(d_nats / np.log(base)), 'd_se': d_se,
            'phi': fit['phi'], 'sigma': fit['sigma'],
            'phi_critical': phi_c,
            'sigma_critical': float(fit['sigma'] * np.sqrt(mean_r)),
            'order': order, 'beta': int(beta)}
