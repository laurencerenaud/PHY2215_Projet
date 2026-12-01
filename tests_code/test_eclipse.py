"""
TESTS générés par l'IA
pour uniquement ces tests> python -m pytest tests_code/test_eclipse.py -v
tous les test> python -m pytest tests_code/ -v
all passed
"""


import numpy as np
from modele import fraction_eclipse, eclairement

R = 6371e3
h = 500e3
tau = 5400.0


def test_aucune_eclipse():
    beta = np.deg2rad(80)
    f_E = fraction_eclipse(beta, R, h)

    assert f_E == 0
    assert eclairement(tau / 2, tau, f_E) == 1


def test_eclipse_milieu_orbite():
    beta = 0.0
    f_E = fraction_eclipse(beta, R, h)

    assert f_E > 0
    assert eclairement(tau / 2, tau, f_E) == 0


def test_eclairement_midi_solaire():
    f_E = fraction_eclipse(0, R, h)

    assert eclairement(0, tau, f_E) == 1


def test_periodicite_eclipse():
    f_E = fraction_eclipse(0, R, h)

    for t in [0, tau/4, tau/2, 3*tau/4]:
        assert eclairement(t, tau, f_E) == eclairement(
            t + tau, tau, f_E
        )


def test_symetrie_beta():
    beta = np.deg2rad(30)

    assert np.isclose(
        fraction_eclipse(beta, R, h),
        fraction_eclipse(-beta, R, h)
    )
