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

    import csv

    # Ordre des faces
    faces = ["zen", "nad", "+v", "-v", "N", "S"]

    # Géométrie du CubeSat 3U
    L = 0.3405
    l = 0.10
    M = 4.0

    A, masses = geometrie(L, l, M)

    # Matériau de surface : (absorptivité, émissivité)
    revetements = {
        "Aluminium poli": (0.15, 0.05),
        "Aluminium brillant": (0.30, 0.31),
        "AZW-LA-II": (0.09, 0.91),
        "Aeroglaze A276": (0.26, 0.88),
        "Teflon argente": (0.08, 0.78)
    }

    # Paramètres communs aux simulations
    c = 900.0
    C = masses * c
    G = 1.0

    h = 500e3
    tau = periode_orbitale(h)
    beta = np.deg2rad(30)

    q_soleil = 1361.0

    a, q_IR = flux_terrestres(beta)
    f_E = fraction_eclipse(beta, R_TERRE, h)

    # Intégration temporelle
    dt_souhaite = 1.0
    nb_orbites = 70
    tolerance = 0.01

    # Même nombre de pas pour chaque orbite
    n = round(tau / dt_souhaite)
    dt = tau / n

    temps = np.arange(nb_orbites * n + 1) * dt

    print(f"Période orbitale : {tau / 60:.4f} min")
    print(f"Pas temporel : {dt:.6f} s")

    # Résultats pour la comparaison
    resultats = []
    min_globaux = []
    max_globaux = []

    for nom, (alpha, epsilon) in revetements.items():

        print(f"\n--- {nom} ---")

        # Chaque matériau part des mêmes conditions initiales
        temperatures = np.full(6, 290.0)

        # Système différentiel pour ce matériau
        f = lambda t, T: derivees(
            t, T, C, A, alpha, epsilon,
            q_soleil, beta, tau, f_E,
            a, q_IR, G
        )

        T = np.zeros((len(temps), 6))
        T[0] = temperatures

        # Intégration RK4
        for i in range(len(temps) - 1):
            T[i + 1] = rk4(
                f, temps[i], T[i], dt
            )

        # Les deux dernières orbites,
        # échantillonnées aux mêmes phases
        derniere = T[-(n + 1):]
        precedente = T[-(2*n + 1):-n]

        ecart = np.max(
            np.abs(derniere - precedente)
        )
        # Première orbite satisfaisant le critère de périodicité
        orbite_convergence = None

        for k in range(1, nb_orbites):
            orbite_actuelle = T[k * n:(k + 1) * n + 1]
            orbite_precedente = T[(k - 1) * n:k * n + 1]

            ecart_k = np.max(np.abs(orbite_actuelle - orbite_precedente))

            if ecart_k < tolerance:
                orbite_convergence = k + 1
                break

        print(f"Première orbite satisfaisant le critère : "
              f"{orbite_convergence}")

        print(f"Écart entre orbites : {ecart:.3e} K")

        if ecart < tolerance:
            print("Critère de périodicité satisfait.")
        else:
            print("Critère NON satisfait : augmenter nb_orbites.")

        # Extrema sur la dernière orbite
        minima = derniere.min(axis=0) - 273.15
        maxima = derniere.max(axis=0) - 273.15

        print("Minima (°C) :", np.round(minima, 3))
        print("Maxima (°C) :", np.round(maxima, 3))

        min_globaux.append(minima.min())
        max_globaux.append(maxima.max())

        # Conserver les résultats de chaque face
        for j, face in enumerate(faces):
            resultats.append([
                nom, alpha, epsilon,
                face, minima[j], maxima[j],
                ecart, nb_orbites
            ])

        # Graphique du scénario de référence
        if nom == "Aluminium poli":

            plt.figure(figsize=(10, 5))

            for j, face in enumerate(faces):
                plt.plot(
                    temps / 60,
                    T[:, j] - 273.15,
                    label=face
                )

            plt.xlabel("Temps (min)")
            plt.ylabel("Température (°C)")
            plt.title("CubeSat sans revêtement - aluminium poli")
            plt.legend()
            plt.grid()
            plt.tight_layout()

            plt.savefig(
                "temperatures_reference.pdf",
                bbox_inches="tight"
            )
            plt.show()

    # Sauvegarder les résultats dans un CSV
    with open(
        "resultats_revetements.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as fichier:

        writer = csv.writer(fichier)

        writer.writerow([
            "Revetement", "alpha", "epsilon",
            "Face", "T_min_C", "T_max_C",
            "Ecart_K", "Nb_orbites"
        ])

        writer.writerows(resultats)


    # Graphique comparatif : écarts par rapport à l'aluminium poli

    noms = list(revetements.keys())

    minima = np.array(min_globaux)
    maxima = np.array(max_globaux)

    delta_min = minima - minima[0]
    delta_max = maxima - maxima[0]

    x = np.arange(len(noms))
    largeur = 0.35

    plt.figure(figsize=(10, 5))

    plt.bar(x - largeur / 2, delta_min, largeur,
            color="royalblue", label="Écart du minimum")

    plt.bar(x + largeur / 2, delta_max, largeur,
            color="firebrick", label="Écart du maximum")

    plt.axhline(0, color="black", linewidth=0.8)

    plt.xticks(x, noms, rotation=20, ha="right")
    plt.ylabel("Écart par rapport à l'aluminium poli (°C)")
    plt.title("Influence des revêtements sur les températures extrêmes")
    plt.legend()
    plt.grid(axis="y", alpha=0.2)
    plt.tight_layout()

    plt.savefig("comparaison_relative.pdf", bbox_inches="tight")
    plt.close()


    # Étude de sensibilité à la conductance thermique

    for G_test in [0.1, 10.0]:
        print(f"\n=== G = {G_test} W/K ===")

        min_G = []
        max_G = []
        convergences = []

        for nom, (alpha, epsilon) in revetements.items():

            T_actuelle = np.full(6, 290.0)
            precedente = None
            orbite_conv = None

            f = lambda t, T: derivees(
                t, T, C, A, alpha, epsilon,
                q_soleil, beta, tau, f_E,
                a, q_IR, G_test
            )

            for k in range(1, nb_orbites + 1):

                orbite = np.zeros((n + 1, 6))
                orbite[0] = T_actuelle

                for i in range(n):
                    t = ((k - 1) * n + i) * dt
                    orbite[i + 1] = rk4(
                        f, t, orbite[i], dt
                    )

                T_actuelle = orbite[-1].copy()

                if precedente is not None:
                    ecart = np.max(
                        np.abs(orbite - precedente)
                    )

                    if ecart < tolerance:
                        orbite_conv = k
                        break

                precedente = orbite

            if orbite_conv is None:
                print(f"{nom}: non convergé")
                min_G.append(np.nan)
                max_G.append(np.nan)
                convergences.append(None)
            else:
                min_G.append(orbite.min() - 273.15)
                max_G.append(orbite.max() - 273.15)
                convergences.append(orbite_conv)

        print("\nComparaison avec l'aluminium poli :")

        for i, nom in enumerate(revetements):
            dmin = min_G[i] - min_G[0]
            dmax = max_G[i] - max_G[0]

            print(f"{nom:20s} "
                  f"Delta Tmin = {dmin:+8.2f} °C | "
                  f"Delta Tmax = {dmax:+8.2f} °C | "
                  f"Nconv = {convergences[i]}")





if __name__ == "__main__":
    main()






