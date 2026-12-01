"""
Run depuis projet:
pour uniquement ces tests> python -m pytest tests_code/test_rk4.py -v
tous les test> python -m pytest tests_code/ -v
TESTS GÉNÉRÉS PAR L'IA
all passed
"""
import numpy as np
from modele import rk4


def test_rk4_solution_analytique():
    """Compare RK4 à une solution exacte connue."""
    f = lambda t, T: -T

    T0 = np.array([1.0])
    dt = 0.1

    resultat = rk4(f, 0.0, T0, dt)
    attendu = np.exp(-dt)

    np.testing.assert_allclose(resultat, attendu, atol=1e-6)


def test_rk4_derivee_nulle():
    """Si la dérivée est nulle, la température ne change pas."""
    f = lambda t, T: np.zeros_like(T)

    T0 = np.array([290., 285., 300., 295., 280., 310.])

    resultat = rk4(f, 0.0, T0, 10.0)

    np.testing.assert_allclose(resultat, T0)


def test_rk4_derivee_constante():
    """Pour une dérivée constante, RK4 est exact à l'arrondi près."""
    f = lambda t, T: np.full_like(T, 2.0)

    T0 = np.full(6, 290.0)

    resultat = rk4(f, 0.0, T0, 5.0)

    np.testing.assert_allclose(resultat, np.full(6, 300.0))
