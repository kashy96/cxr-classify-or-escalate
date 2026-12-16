"""Temperature scaling (Guo et al., 2017).

One scalar T > 0 divides the logits. It is fitted by minimising the negative
log-likelihood on the validation split only, and then applied unchanged to
the test split. Dividing by T never changes which class is predicted, nor the
order of the confidences, so accuracy, the risk-coverage curve and AURC stay
exactly the same; only the confidence values move.
"""

import numpy as np

from .metrics import nll, softmax


def fit_temperature(logits, labels, lo=0.05, hi=20.0, iters=100):
    """Golden-section search for T on a log scale (NLL is unimodal in T here)."""
    f = lambda log_t: nll(softmax(logits, np.exp(log_t)), labels)  # noqa: E731
    a, b = np.log(lo), np.log(hi)
    g = (np.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    return float(np.exp((a + b) / 2))
