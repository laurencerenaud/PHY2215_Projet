"""
pour uniquement ces tests> python -m pytest tests_code/test_facteurs_incidence.py -v
tous les test> python -m pytest tests_code/ -v
TESTS GÉNÉRÉS PAR L'IA
all passed
"""

import numpy as np
from modele import F

TAU = 5400.0


def test_zenith_midi_solaire():
    facteurs = F(TAU, 0, np.deg2rad(0), 1)

    attendu = np.array([1, 0, 0, 0, 0, 0])

    np.testing.assert_allclose(facteurs, attendu, atol=1e-12)


def test_eclipse():
    facteurs = F(TAU, 0, np.deg2rad(30), 0)

    np.testing.assert_allclose(facteurs, np.zeros(6), atol=1e-12)


def test_beta_positif():
    facteurs = F(TAU, 0, np.deg2rad(30), 1)

    assert np.isclose(facteurs[4], 0.5)
    assert np.isclose(facteurs[5], 0)


def test_beta_negatif():
    facteurs = F(TAU, 0, np.deg2rad(-30), 1)

    assert np.isclose(facteurs[4], 0)
    assert np.isclose(facteurs[5], 0.5)


def test_periodicite():
    beta = np.deg2rad(30)

    F1 = F(TAU, 100, beta, 1)
    F2 = F(TAU, 100 + TAU, beta, 1)

    np.testing.assert_allclose(F1, F2, atol=1e-12)
