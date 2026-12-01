"""
Run depuis projet:
pour uniquement ces tests> python -m pytest tests_code/test_derivees.py -v
tous les test> python -m pytest tests_code/ -v
TESTS GÉNÉRÉS PAR L'IA
all passed
"""

import numpy as np
from modele import derivees


def test_derivees_nulles():
    """Sans échanges thermiques, les températures restent constantes."""

    A = np.array([0.03, 0.03, 0.01, 0.01, 0.03, 0.03])
    C = np.full(6, 500.0)
    T = np.full(6, 290.0)

    dT = derivees(
        t=0.0,
        temperatures=T,
        C=C,
        A=A,
        alpha=0.0,
        epsilon=0.0,
        q_soleil=0.0,
        beta=0.0,
        tau=5400.0,
        f_E=0.0,
        a=0.0,
        q_IR=0.0,
        G=1.0
    )

    np.testing.assert_allclose(dT, np.zeros(6), atol=1e-12)
