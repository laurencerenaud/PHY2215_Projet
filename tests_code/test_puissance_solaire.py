"""
Run depuis projet:
pour uniquement ces tests> python -m pytest tests_code/test_puissance_solaire.py -v
tous les test> python -m pytest tests_code/ -v
TESTS GÉNÉRÉS PAR L'IA
all passed
"""
import numpy as np
from modele import puissance_solaire, F


# Paramètres de référence
ALPHA = 0.6
Q_SOLEIL = 1361.0  # W/m²
TAU = 5400.0       # s

# Ordre : zénith, nadir, +v, -v, Nord, Sud
A = np.array([0.03, 0.03, 0.01, 0.01, 0.03, 0.03])


def test_puissance_midi_solaire():
    """À beta=0 et theta=0, seul le zénith reçoit le Soleil."""
    facteurs = F(TAU, 0.0, 0.0, 1.0)
    Q = puissance_solaire(ALPHA, A, facteurs, Q_SOLEIL)

    attendu = np.array([24.498, 0, 0, 0, 0, 0])

    np.testing.assert_allclose(Q, attendu, atol=1e-10)


def test_puissance_beta_30():
    """À beta=30 degrés, le zénith et le Nord reçoivent le Soleil."""
    beta = np.deg2rad(30)
    facteurs = F(TAU, 0.0, beta, 1.0)
    Q = puissance_solaire(ALPHA, A, facteurs, Q_SOLEIL)

    attendu = np.array([
        24.498 * np.sqrt(3) / 2,
        0, 0, 0,
        12.249,
        0
    ])

    np.testing.assert_allclose(Q, attendu, atol=1e-10)


def test_puissance_en_eclipse():
    """Pendant l'éclipse, les six puissances solaires sont nulles."""
    facteurs = F(TAU, TAU / 2, np.deg2rad(30), 0.0)
    Q = puissance_solaire(ALPHA, A, facteurs, Q_SOLEIL)

    np.testing.assert_allclose(Q, np.zeros(6), atol=1e-10)


def test_absorptivite_nulle():
    """Si alpha=0, aucune puissance solaire n'est absorbée."""
    facteurs = F(TAU, 0.0, np.deg2rad(30), 1.0)
    Q = puissance_solaire(0.0, A, facteurs, Q_SOLEIL)

    np.testing.assert_allclose(Q, np.zeros(6), atol=1e-10)
