"""
Run depuis projet:
pour uniquement ces tests> python -m pytest tests_code/test_puissance_terrestre.py -v
tous les test> python -m pytest tests_code/ -v
TESTS GÉNÉRÉS PAR L'IA
all passed
"""


import numpy as np
from modele import flux_terrestres, puissance_terrestre

EPSILON = 0.8
ALPHA = 0.6
Q_SOLEIL = 1361.0

# Ordre : zénith, nadir, +v, -v, Nord, Sud
A = np.array([0.03, 0.03, 0.01, 0.01, 0.03, 0.03])


def test_beta_inferieur_30():
    """À 29°, on utilise a=0.14 et q_IR=228."""
    a, q_IR = flux_terrestres(np.deg2rad(29))

    assert a == 0.14
    assert q_IR == 228.0


def test_beta_egal_30():
    """À exactement 30°, on utilise la deuxième branche."""
    a, q_IR = flux_terrestres(np.deg2rad(30))

    assert a == 0.19
    assert q_IR == 218.0


def test_beta_superieur_30():
    """À 31°, on utilise a=0.19 et q_IR=218."""
    a, q_IR = flux_terrestres(np.deg2rad(31))

    assert a == 0.19
    assert q_IR == 218.0


def test_puissances_beta_30():
    """Vérifie les deux puissances reçues par le nadir."""
    a, q_IR = flux_terrestres(np.deg2rad(30))

    Q_albedo, Q_IR = puissance_terrestre(
        ALPHA, EPSILON, A, 1.0, a, Q_SOLEIL, q_IR
    )

    attendu_albedo = np.array([0, 4.65462, 0, 0, 0, 0])
    attendu_IR = np.array([0, 5.232, 0, 0, 0, 0])

    np.testing.assert_allclose(Q_albedo, attendu_albedo)
    np.testing.assert_allclose(Q_IR, attendu_IR)


def test_puissances_pendant_eclipse():
    """L'albédo s'annule, mais l'IR terrestre demeure."""
    a, q_IR = flux_terrestres(np.deg2rad(30))

    Q_albedo, Q_IR = puissance_terrestre(
        ALPHA, EPSILON, A, 0.0, a, Q_SOLEIL, q_IR
    )

    np.testing.assert_allclose(Q_albedo, np.zeros(6))
    assert np.isclose(Q_IR[1], 5.232)


def test_absorptivite_nulle():
    """Alpha=0 annule l'albédo, mais pas l'IR terrestre."""
    a, q_IR = flux_terrestres(np.deg2rad(30))

    Q_albedo, Q_IR = puissance_terrestre(
        0.0, EPSILON, A, 1.0, a, Q_SOLEIL, q_IR
    )

    np.testing.assert_allclose(Q_albedo, np.zeros(6))
    assert np.isclose(Q_IR[1], 5.232)
