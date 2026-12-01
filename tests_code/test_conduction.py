"""
Run depuis projet:
pour uniquement ces tests> python -m pytest tests_code/test_conduction.py -v
tous les test> python -m pytest tests_code/ -v
TESTS GÉNÉRÉS PAR L'IA
all passed
"""

import numpy as np
from modele import puissance_conduction


def test_temperatures_identiques():
    """Aucun échange si toutes les faces ont la même température."""
    T = np.full(6, 290.0)

    Q = puissance_conduction(T, 1.0)

    np.testing.assert_allclose(Q, np.zeros(6))

def test_conservation_energie():
    """La conduction ne crée ni ne détruit d'énergie."""
    T = np.array([300., 280., 290., 310., 295., 285.])

    Q = puissance_conduction(T, 1.0)

    assert np.isclose(Q.sum(), 0.0, atol=1e-10)


def test_zenith_plus_chaud():
    """Le zénith chaud cède de l'énergie à ses quatre voisines."""
    T = np.array([300., 290., 290., 290., 290., 290.])

    Q = puissance_conduction(T, 1.0)

    attendu = np.array([-40., 0., 10., 10., 10., 10.])

    np.testing.assert_allclose(Q, attendu)


def test_proportionnalite_conductance():
    """Doubler G double les puissances échangées."""
    T = np.array([300., 280., 290., 310., 295., 285.])

    Q1 = puissance_conduction(T, 1.0)
    Q2 = puissance_conduction(T, 2.0)

    np.testing.assert_allclose(Q2, 2 * Q1)
