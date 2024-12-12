// prop_ep_mpi_omp.c
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <string.h>
#include <time.h>
#include <mpi.h>
#include <omp.h>

// Chances de transmettre l'infection à la cellule voisine (5%)
#define PROBABILITE_INFECTION 0.05
// Temps avant d'avoir une chance de guérison : 7 jours
#define DUREE_INFECTION 7
// Chances de guérir une fois que DUREE_INFECTION jours sont passés (10%)
#define PROBABILITE_GUERISON 0.1

// États possibles des cellules
#define SAIN 0
#define INFECTE 1
#define GUERI 2

// Variables globales pour les graines aléatoires
unsigned *global_rand_seeds = NULL;

// Initialisation du générateur de nombres aléatoires pour la simulation séquentielle
void init_rand_sequentiel(int taille) {
    unsigned seed_base = 42;
    global_rand_seeds = malloc(taille * taille * sizeof(unsigned));
    for(int i = 0; i < taille; i++)
        for(int j = 0; j < taille; j++)
            global_rand_seeds[i * taille + j] = seed_base + i * taille + j;
}

// Tire un nombre aléatoire avec une probabilité passée en paramètre pour la simulation séquentielle
int tire_alea_sequentiel(double proba, int x, int y, int taille) {
    return (((double)rand_r(&(global_rand_seeds[x * taille + y])) / RAND_MAX) < proba);
}

// Afficher la grille (format texte simple)
void afficher_grille(int taille, int (*grille)[taille], int jour) {
    printf("--------Jour %d-------\n", jour);
    for (int i = 0; i < taille; i++) {
        for (int j = 0; j < taille; j++) {
            printf("%d", grille[i][j]);
        }
        printf("\n");
    }
    printf("\n");
}

// Initialisation de la grille séquentielle
void initialiser_grille_sequentiel(int taille, int (*grille)[taille], int nb_infectes) {
    // Toutes les cellules sont saines
    for (int i = 0; i < taille; i++)
        for (int j = 0; j < taille; j++)
            grille[i][j] = SAIN;

    // Infecter quelques cellules aléatoirement
    for (int i = 0; i < nb_infectes; i++) {
        int x = rand_r(&global_rand_seeds[0]) % taille;
        int y = rand_r(&global_rand_seeds[0]) % taille;
        grille[x][y] = INFECTE;
    }
}

// Calcul de la nouvelle valeur en x,y pour la simulation séquentielle
int update_xy(int taille, int (*grille)[taille], int (*temps_infection)[taille],
             int x, int y) {
    if (grille[x][y] == INFECTE) {
        // Gestion de la guérison
        temps_infection[x][y]++;
        if (temps_infection[x][y] >= DUREE_INFECTION &&
            tire_alea_sequentiel(PROBABILITE_GUERISON, x, y, taille)) {
            return GUERI;
        }
    }
    else if (grille[x][y] == SAIN) {
        // Gestion de la propagation de l'épidémie

        // Compte le nombre de voisins infectés
        int directions[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
        int voisins_infectes = 0;
        for (int d = 0; d < 4; d++) {
            int nx = x + directions[d][0];
            int ny = y + directions[d][1];
            // Vérifie que le voisin est dans la grille et est infecté
            if (nx >= 0 && nx < taille && ny >= 0 && ny < taille) {
                if (grille[nx][ny] == INFECTE) {
                    voisins_infectes++;
                }
            }
        }
        // Tente d'infecter la cellule
        if (tire_alea_sequentiel(PROBABILITE_INFECTION * voisins_infectes, x, y, taille)) {
            return INFECTE;
        }
    }
    // Sinon, ne change pas l'état de cette cellule
    return grille[x][y];
}

// Fonction de simulation séquentielle
void simuler_propagation_sequentiel(int taille, int (*grille)[taille], int nb_jours) {
    // Faire une copie pour calculer une nouvelle grille à chaque étape
    int (*grille_copie)[taille] = malloc(sizeof(int) * taille * taille);

    // Pour gérer la guérison éventuelle
    int (*temps_infection)[taille] = calloc(taille * taille, sizeof(int));

    // Boucle de temps
    for (int jour = 1; jour <= nb_jours; jour++) {
        // Met à jour la copie de la grille
        for (int x = 0; x < taille; x++) {
            for (int y = 0; y < taille; y++) {
                grille_copie[x][y] = update_xy(taille, grille, temps_infection, x, y);
            }
        }

        // Échange de grille et grille_copie pour le calcul du prochain jour :
        int (*tmp)[taille] = grille;
        grille = grille_copie;
        grille_copie = tmp;
    }

    free(grille_copie);
    free(temps_infection);
}

// Initialisation du générateur de nombres aléatoires pour la simulation parallèle
unsigned *init_rand_parallel(int taille, int start, int local_taille) {
    unsigned seed_base = 42;
    unsigned *local_rand_seeds = malloc(local_taille * taille * sizeof(unsigned));
    for (int i = 0; i < local_taille; i++) {
        for (int j = 0; j < taille; j++) {
            int x_global = start + i;
            local_rand_seeds[i * taille + j] = seed_base + x_global * taille + j;
        }
    }
    return local_rand_seeds;
}

// Tire un nombre aléatoire avec une probabilité passée en paramètre pour la simulation parallèle
int tire_alea_parallel(double proba, int x_global, int y, int start, int taille, unsigned *local_rand_seeds) {
    int local_x = x_global - start;
    return (((double)rand_r(&local_rand_seeds[local_x * taille + y]) / RAND_MAX) < proba);
}

// Fonction de simulation parallèle MPI+OpenMP
void simuler_propagation_parallel(int taille, int (*local_grille)[taille],
                                  int (*local_grille_copie)[taille],
                                  int nb_jours, int start, int local_taille,
                                  unsigned *local_rand_seeds,
                                  MPI_Comm comm) {
    // Pour gérer la guérison éventuelle
    int (*temps_infection)[taille] = calloc(local_taille * taille, sizeof(int));

    // Définir les voisins
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    int top_neighbor = (rank == 0) ? MPI_PROC_NULL : rank - 1;
    int bottom_neighbor = (rank == size - 1) ? MPI_PROC_NULL : rank + 1;

    // Buffers pour les lignes reçues
    int *recv_top_line = malloc(taille * sizeof(int));
    int *recv_bottom_line = malloc(taille * sizeof(int));

    // Boucle de temps
    for (int jour = 1; jour <= nb_jours; jour++) {
        // Échanger les bordures avec les voisins
        MPI_Sendrecv(local_grille[0], taille, MPI_INT, top_neighbor, 0,
                     recv_bottom_line, taille, MPI_INT, bottom_neighbor, 0,
                     comm, MPI_STATUS_IGNORE);

        MPI_Sendrecv(local_grille[local_taille - 1], taille, MPI_INT, bottom_neighbor, 1,
                     recv_top_line, taille, MPI_INT, top_neighbor, 1,
                     comm, MPI_STATUS_IGNORE);

        // Mise à jour de la grille parallèle en parallèle avec OpenMP
        #pragma omp parallel for collapse(2) schedule(static)
        for(int x = 0; x < local_taille; x++) {
            for(int y = 0; y < taille; y++) {
                int x_global = start + x;
                int etat = local_grille[x][y];
                int new_etat = etat;

                if (etat == INFECTE) {
                    // Gestion de la guérison
                    temps_infection[x][y]++;
                    if (temps_infection[x][y] >= DUREE_INFECTION &&
                        tire_alea_parallel(PROBABILITE_GUERISON, x_global, y, start, taille, local_rand_seeds)) {
                        new_etat = GUERI;
                    }
                }
                else if (etat == SAIN) {
                    // Gestion de la propagation de l'épidémie

                    // Compte le nombre de voisins infectés
                    int directions[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
                    int voisins_infectes = 0;
                    for (int d = 0; d < 4; d++) {
                        int nx = x + directions[d][0];
                        int ny = y + directions[d][1];
                        if (nx < 0) {
                            // Voisin du haut reçu
                            if (recv_top_line[ny] == INFECTE) {
                                voisins_infectes++;
                            }
                        }
                        else if (nx >= local_taille) {
                            // Voisin du bas reçu
                            if (recv_bottom_line[ny] == INFECTE) {
                                voisins_infectes++;
                            }
                        }
                        else {
                            // Voisin local
                            if (local_grille[nx][ny] == INFECTE) {
                                voisins_infectes++;
                            }
                        }
                    }
                    // Tente d'infecter la cellule
                    if (tire_alea_parallel(PROBABILITE_INFECTION * voisins_infectes, x_global, y, start, taille, local_rand_seeds)) {
                        new_etat = INFECTE;
                    }
                }
                // Sinon, ne change pas l'état de cette cellule

                local_grille_copie[x][y] = new_etat;
            }
        }

        // Échange des pointeurs pour la prochaine itération
        int (*tmp)[taille] = local_grille;
        local_grille = local_grille_copie;
        local_grille_copie = tmp;
    }

    free(temps_infection);
    free(recv_top_line);
    free(recv_bottom_line);
}

// Fonction pour comparer deux grilles
int comparer_grilles(int taille, int (*grille1)[taille], int (*grille2)[taille]) {
    for(int i = 0; i < taille; i++) {
        for(int j = 0; j < taille; j++) {
            if(grille1[i][j] != grille2[i][j]) {
                return 0; // Différent
            }
        }
    }
    return 1; // Identique
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Valeurs par défaut
    int taille = 12;
    int nb_infectes_initial = 3;
    int nb_jours = 10;

    // Lecture des paramètres sur le processus maître
    if(rank == 0) {
        if(argc == 4) {
            taille = atoi(argv[1]);
            nb_infectes_initial = atoi(argv[2]);
            nb_jours = atoi(argv[3]);
        } else if(argc !=1 && argc !=4) {
            fprintf(stderr, "Usage: %s [taille_grille nb_infectes_initial nb_jours]\n", argv[0]);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    // Diffusion des paramètres à tous les processus
    MPI_Bcast(&taille, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&nb_infectes_initial, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&nb_jours, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if(taille <=0) {
        if(rank ==0) fprintf(stderr, "Taille invalide\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    if(rank ==0) {
        fprintf(stderr, "Calcul de la propagation\n[taille=%d, nb_infectes_initial=%d, nb_jours=%d]\n",
                taille, nb_infectes_initial, nb_jours);
    }

    // Décomposition du domaine
    int base = taille / size;
    int remainder = taille % size;
    int local_taille = base + (rank < remainder ? 1 : 0);
    int start = rank * base + (rank < remainder ? rank : remainder);

    // Allocation des grilles locales pour la simulation parallèle
    // +2 pour les lignes fantômes (top et bottom)
    int (*local_grille)[taille] = malloc((local_taille) * taille * sizeof(int));
    int (*local_grille_copie)[taille] = malloc((local_taille) * taille * sizeof(int));

    // Allocation de la grille séquentielle et parallèle sur le processus maître
    int *sendcounts = NULL;
    int *displs = NULL;
    int (*global_grille_sequentiel)[taille] = NULL;
    int (*global_grille_parallel)[taille] = NULL;

    if(rank ==0) {
        // Initialisation de la grille séquentielle
        global_grille_sequentiel = malloc(taille * taille * sizeof(int));
        init_rand_sequentiel(taille);
        initialiser_grille_sequentiel(taille, global_grille_sequentiel, nb_infectes_initial);

        // Préparation de Scatterv pour la simulation parallèle
        sendcounts = malloc(size * sizeof(int));
        displs = malloc(size * sizeof(int));
        for(int r=0; r<size; r++) {
            sendcounts[r] = (base + (r < remainder ? 1 : 0)) * taille;
            displs[r] = r > 0 ? displs[r-1] + sendcounts[r-1] : 0;
        }
    }

    // Distribution de la grille séquentielle aux processus pour la simulation parallèle
    MPI_Scatterv(rank==0 ? (int*)global_grille_sequentiel : NULL,
                 sendcounts, displs, MPI_INT,
                 local_grille[0], local_taille * taille, MPI_INT,
                 0, MPI_COMM_WORLD);

    // Initialisation des graines pour la simulation parallèle
    unsigned *local_rand_seeds = init_rand_parallel(taille, start, local_taille);

    // Création d'une copie locale pour la simulation parallèle
    memcpy(local_grille_copie, local_grille, local_taille * taille * sizeof(int));

    // Simulation Séquentielle (Processus Maître uniquement)
    double t0_sequentiel = 0.0, t1_sequentiel = 0.0;
    if(rank ==0) {
        t0_sequentiel = MPI_Wtime();
        simuler_propagation_sequentiel(taille, global_grille_sequentiel, nb_jours);
        t1_sequentiel = MPI_Wtime();
    }

    // Simulation Parallèle
    double t0_parallel = MPI_Wtime();
    simuler_propagation_parallel(taille, local_grille, local_grille_copie,
                                 nb_jours, start, local_taille,
                                 local_rand_seeds, MPI_COMM_WORLD);
    double t1_parallel = MPI_Wtime();
    double temps_parallel = t1_parallel - t0_parallel;

    // Rassemblement de la grille parallèle sur le processus maître
    if(rank ==0) {
        global_grille_parallel = malloc(taille * taille * sizeof(int));
    }

    MPI_Gatherv(local_grille[0], local_taille * taille, MPI_INT,
                rank==0 ? (int*)global_grille_parallel : NULL,
                sendcounts, displs, MPI_INT,
                0, MPI_COMM_WORLD);

    // Comparaison des grilles et affichage des résultats (Processus Maître uniquement)
    if(rank ==0) {
        // Comparer la grille séquentielle et la grille parallèle
        int identiques = 1;
        for(int i=0; i<taille && identiques; i++) {
            for(int j=0; j<taille && identiques; j++) {
                if(global_grille_sequentiel[i][j] != global_grille_parallel[i][j]) {
                    identiques = 0;
                }
            }
        }

        if(identiques) {
            printf("Les grilles séquentielle et parallèle sont IDENTIQUES.\n");
        } else {
            printf("Les grilles séquentielle et parallèle sont DIFFERENTES.\n");
        }

        // Afficher les grilles si elles sont petites
        if(taille <= 20) {
            printf("Grille Séquentielle après simulation :\n");
            afficher_grille(taille, global_grille_sequentiel, nb_jours);

            printf("Grille Parallèle après simulation :\n");
            afficher_grille(taille, global_grille_parallel, nb_jours);
        }

        // Afficher les temps d'exécution
        printf("Temps d'exécution Séquentiel : %lf s\n", t1_sequentiel - t0_sequentiel);
        printf("Temps d'exécution Parallèle (MPI+OpenMP) : %lf s\n", temps_parallel);
    }

    // Libération de la mémoire
    if(rank ==0) {
        free(global_grille_sequentiel);
        free(sendcounts);
        free(displs);
        free(global_grille_parallel);
        free(global_rand_seeds);
    }
    free(local_grille);
    free(local_grille_copie);
    free(local_rand_seeds);

    MPI_Finalize();
    return 0;
}

