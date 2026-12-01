"""
Run depuis projet:
pour uniquement ces tests> python -m pytest tests_code/test_rayonnement.py -v
tous les test> python -m pytest tests_code/ -v
TESTS GÉNÉRÉS PAR L'IA
all passed
"""

import numpy as np
from modele import puissance_rayonnement, SIGMA

A = np.array([0.03, 0.03, 0.01, 0.01, 0.03, 0.03])


def test_rayonnement_uniforme():
    """Les faces de même aire et température émettent la même puissance."""
    T = np.full(6, 290.0)
    Q = puissance_rayonnement(0.8, A, T)

    attendu = 0.8 * SIGMA * A * 290.0**4
    np.testing.assert_allclose(Q, attendu)

    assert np.isclose(Q[0], Q[1])
    assert np.isclose(Q[2], Q[3])


def test_dependance_temperature():
    """Doubler T multiplie la puissance émise par 16."""
    T1 = np.full(6, 200.0)
    T2 = np.full(6, 400.0)

    Q1 = puissance_rayonnement(0.8, A, T1)
    Q2 = puissance_rayonnement(0.8, A, T2)

    np.testing.assert_allclose(Q2, 16 * Q1)


def test_emissivite_nulle():
    """Une émissivité nulle implique un rayonnement nul."""
    T = np.full(6, 290.0)
    Q = puissance_rayonnement(0.0, A, T)

    np.testing.assert_allclose(Q, np.zeros(6))


def test_dependance_aire():
    """À température égale, la puissance est proportionnelle à l'aire."""
    T = np.full(6, 290.0)
    Q = puissance_rayonnement(0.8, A, T)

    assert np.isclose(Q[0], 3 * Q[2])
    assert np.isclose(Q[4], 3 * Q[3])
