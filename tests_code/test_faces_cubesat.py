"""
TESTS générés par l'IA
pour uniquement ces tests> python -m pytest tests_code/test_faces_cubesat.py -v
tous les test> python -m pytest tests_code/ -v
all passed
"""


import numpy as np
from modele import geometrie

L = 0.3405
l = 0.10
M = 4.0

def test_aires():
    A, masses = geometrie(L, l, M)


    attendu = np.array([
        0.03405, 0.03405, 0.01, 0.01, 0.03405, 0.03405
    ])
    np.testing.assert_allclose(A, attendu)


def test_surface_totale():
    A, masses = geometrie(0.3405, 0.10, 4.0)

    assert np.isclose(A.sum(), 0.1562)


def test_masse_totale():
    A, masses = geometrie(0.3405, 0.10, 4.0)

    assert np.isclose(masses.sum(), 4.0)


def test_masse_proportionnelle_aux_aires():
    A, masses = geometrie(0.3405, 0.10, 4.0)

    # Le rapport masse/aire doit être identique
    # pour toutes les faces.
    rapports = masses / A

    np.testing.assert_allclose(
        rapports,
        np.full(6, 4.0 / 0.1562)
    )



