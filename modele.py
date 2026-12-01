"""
Fichier principal: contient toute la modélisation et les calculs numériques
"""


import numpy as np
import matplotlib.pyplot as plt

# constante de Stefan–Boltzmann
SIGMA = 5.670374419e-8
R_TERRE = 6.371e6 # mètres

MU_TERRE = 3.986004418e14  # m³/s² #######################################################################################################


def periode_orbitale(h: float) -> float:
    """Période d'une orbite circulaire à l'altitude h (s)."""
    return 2 * np.pi * np.sqrt((R_TERRE + h)**3 / MU_TERRE)


def geometrie(L, l, M):
    A = np.array([
        L*l, L*l, l*l, l*l, L*l, L*l
    ])
    masses = M * A / A.sum()
    return A, masses


def fraction_eclipse(beta: float, R: float, h: float) -> float:
    """
    Calcule la fraction de la période orbitale passée en éclipse.

    beta : angle solaire en radians
    R : rayon terrestre en mètres (R_TERRE)
    h : altitude du satellite en mètres
    """
    beta_critique = np.arcsin(R / (R + h))

    if abs(beta) >= beta_critique:
        return 0.0

    argument = np.sqrt(h**2 + 2*R*h) / ((R + h) * np.cos(beta))

    #np.clip: éviter de dépasser +/-1 acs d'errs d'arrondi
    return np.arccos(np.clip(argument, -1.0, 1.0)) / np.pi



def eclairement(t: float, periode_orbite: float, f_E: float) -> float:
    """
    Retourne 0 pendant l'éclipse et 1 sinon.
    Le cycle se répète à chaque orbite.
    """
    if f_E == 0:
        return 1.0

    u = t % periode_orbite

    t_in = periode_orbite * (1 - f_E) / 2
    t_out = periode_orbite * (1 + f_E) / 2

    if t_in <= u <= t_out:
        return 0.0

    return 1.0



def F(periode_orbite:float, t:float, beta: float, s: float):
    """
    Facteur d'incidence
    :param periode_orbite: tau
    :param t: temps
    :param beta: angle entre plan du flux solaire et plan orbital
    :param s: fonction d'éclairsissement = 0 ou 1
    :return: np.array
    """

    theta = 2*np.pi * t / periode_orbite
    F_zen = s * max(0, np.cos(theta) * np.cos(beta))
    F_nad = s * max(0, -np.cos(theta) * np.cos(beta))

    F_pv = s * max(0, -np.sin(theta) * np.cos(beta))
    F_mv = s * max(0, np.sin(theta) * np.cos(beta))

    F_N = s * max(0, np.sin(beta))
    F_S = s * max(0, -np.sin(beta))

    return np.array([F_zen, F_nad, F_pv, F_mv, F_N, F_S])



def puissance_solaire(alpha, A, facteurs, q_soleil):
    """
    Puissance solaire absorbée par les six faces (W).

    alpha : absorptivité solaire commune
    A : tableau des aires (m²)
    facteurs : tableau des six facteurs d'incidence
    q_soleil : flux solaire incident (W/m²)
    """
    return alpha * A * facteurs * q_soleil


def flux_terrestres(beta: float):
    if beta < np.deg2rad(30):
        return 0.14, 228.0

    return 0.19, 218.0


def puissance_terrestre(alpha, epsilon, A, s, a, q_soleil, q_IR):
    """
    Puissances reçues de la Terre par les six faces (W).

    Les apports terrestres sont appliqués uniquement au nadir.
    Ordre : zénith, nadir, +v, -v, Nord, Sud
    """
    Q_albedo = np.zeros(6)
    Q_IR = np.zeros(6)

    Q_albedo[1] = s * a * alpha * A[1] * q_soleil
    Q_IR[1] = epsilon * A[1] * q_IR
    return Q_albedo, Q_IR


def puissance_rayonnement(epsilon, A, temperatures):
    """
    Puissance thermique émise par les six faces (W).

    epsilon : émissivité infrarouge commune
    A : tableau des aires (m²)
    temperatures : tableau des températures (K)
    """
    return epsilon * SIGMA * A * temperatures**4


def puissance_conduction(temperatures, G):
    """
    Puissance nette de conduction reçue par chaque face (W).

    temperatures : tableau de 6 températures (K)
    G : conductance thermique entre faces adjacentes (W/K)
    """
    voisins = [
        [2, 3, 4, 5],  # Zénith
        [2, 3, 4, 5],  # Nadir
        [0, 1, 4, 5],  # +v
        [0, 1, 4, 5],  # -v
        [0, 1, 2, 3],  # Nord
        [0, 1, 2, 3]   # Sud
    ]

    Q_cond = np.zeros(6)

    for j in range(6):
        for k in voisins[j]:
            Q_cond[j] += G * (temperatures[k] - temperatures[j])

    return Q_cond



def derivees(t, temperatures, C, A, alpha, epsilon,
             q_soleil, beta, tau, f_E, a, q_IR, G):
    """
    Calcule les six dérivées de température (K/s).
    """

    # Éclairement et facteurs d'incidence
    s = eclairement(t, tau, f_E)
    facteurs = F(tau, t, beta, s)

    # Puissances reçues
    Q_sol = puissance_solaire(alpha, A, facteurs, q_soleil)

    Q_albedo, Q_IR = puissance_terrestre(
        alpha, epsilon, A, s, a, q_soleil, q_IR
    )

    # Conduction et rayonnement émis
    Q_cond = puissance_conduction(temperatures, G)
    Q_rad = puissance_rayonnement(epsilon, A, temperatures)

    # Bilan énergétique des six faces (W)
    Q_net = Q_sol + Q_albedo + Q_IR + Q_cond - Q_rad

    # Dérivées des températures (K/s)
    return Q_net / C



def rk4(f, t, T, dt):
    """
    Effectue un pas de Runge-Kutta d'ordre 4.

    f : fonction f(t, T) retournant les six dérivées (K/s)
    t : temps actuel (s)
    T : tableau des six températures actuelles (K)
    dt : pas de temps (s)
    """
    k1 = dt * f(t, T)
    k2 = dt * f(t + dt/2, T + k1/2)
    k3 = dt * f(t + dt/2, T + k2/2)
    k4 = dt * f(t + dt, T + k3)

    return T + (k1 + 2*k2 + 2*k3 + k4) / 6





def main():

    # Ordre : 0 zénith, 1 nadir, 2 +v, 3 -v, 4 Nord, 5 Sud
    faces = ["zen", "nad", "+v", "-v", "N", "S"]

    # Géométrie du CubeSat 3U
    L = 0.30   # m
    l = 0.10   # m
    M = 4.0    # kg

    A, masses = geometrie(L, l, M)

    # Propriétés thermiques (valeurs actuelles de travail)
    epsilon = 0.8
    alpha = 0.6
    c = 900.0  # J/(kg K)

    C = masses * c

    # Températures initiales
    temperatures = np.full(6, 290.0)

    # Paramètres orbitaux
    h = 500e3        # m
    tau = periode_orbitale(h)

    print("Période orbitale (min) :", tau / 60)
    beta = np.deg2rad(30)

    # Flux solaire incident
    q_soleil = 1361.0  # W/m²

    # Éclipse et facteurs d'incidence
    f_E = fraction_eclipse(beta, R_TERRE, h)

    t = 0.0
    s = eclairement(t, tau, f_E)
    facteurs = F(tau, t, beta, s)

    # Puissance solaire absorbée
    Q_sol = puissance_solaire(alpha, A, facteurs, q_soleil)

    # print("Faces :", faces)
    # print("Facteurs d'incidence :", facteurs)
    # print("Puissances solaires (W) :", Q_sol)

    a, q_IR = flux_terrestres(beta)

    Q_albedo, Q_IR = puissance_terrestre(
        alpha, epsilon, A, s, a, q_soleil, q_IR
    )

    # print("Albédo (W) :", Q_albedo)
    # print("IR terrestre (W) :", Q_IR)

    Q_rad = puissance_rayonnement(epsilon, A, temperatures)
    # print("Rayonnement émis (W) :", Q_rad)

    # Paramètre de conduction provisoire
    G = 1.0  # W/K, uniquement pour tester l'intégration

    # Préparer le système différentiel
    a, q_IR = flux_terrestres(beta)
    f_E = fraction_eclipse(beta, R_TERRE, h)

    f = lambda t, T: derivees(
        t, T, C, A, alpha, epsilon,
        q_soleil, beta, tau, f_E, a, q_IR, G
    )

    # Paramètres temporels
    dt = 0.1  # Pas de temps (s)
    nb_orbites = 15
    temps_final = nb_orbites * tau

    temps = np.arange(0, temps_final + dt, dt)

    # Tableau des températures : une ligne par instant,
    # une colonne par face
    T = np.zeros((len(temps), 6))
    T[0] = temperatures

    # Intégration temporelle
    for i in range(len(temps) - 1):
        T[i + 1] = rk4(f, temps[i], T[i], dt)

    T_orbite_precedente = np.array([
        np.interp(temps[-1] - tau, temps, T[:, j])
        for j in range(6)
    ])

    ecart = np.abs(T[-1] - T_orbite_precedente)

    print("Écart maximal entre orbites (K) :", ecart.max())

    print("Écart entre les deux dernières orbites (K) :", ecart)
    print("Écart maximal (K) :", ecart.max())

    print("Températures finales (K) :", T[-1])
    print("Températures minimales (K) :", T.min(axis=0))
    print("Températures maximales (K) :", T.max(axis=0))

    n = int(tau / dt)

    T_derniere_orbite = T[-(n + 1):]

    print("Minima périodiques (°C) :",
          T_derniere_orbite.min(axis=0) - 273.15)

    print("Maxima périodiques (°C) :",
          T_derniere_orbite.max(axis=0) - 273.15)


    for j, face in enumerate(faces):
        plt.plot(temps / 60, T[:, j] - 273.15, label=face)

    plt.xlabel("Temps (min)")
    plt.ylabel("Température (°C)")
    plt.title("Évolution thermique du CubeSat")
    plt.legend()
    plt.grid()

    plt.tight_layout()
    plt.savefig("temperatures_reference.pdf", bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()






