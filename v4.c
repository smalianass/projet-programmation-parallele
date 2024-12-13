#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <mpi.h>
#include <omp.h> // Inclusion de la bibliothèque OpenMP

// Paramètres épidémie
#define PROBABILITE_INFECTION 0.05
#define DUREE_INFECTION 7
#define PROBABILITE_GUERISON 0.1

#define SAIN 0
#define INFECTE 1
#define GUERI 2

// Générateur de nombres aléatoires pour la simulation séquentielle
unsigned *rand_seeds_seq = NULL;

// Prototypes des fonctions
int tire_alea(double proba, unsigned *seed_ptr);
int update_cell(int taille, int gx, int gy, int start_x, int start_y,
               int local_rows, int local_cols, int *local_grille,
               int *temps_infection, unsigned *local_seeds,
               int *top_ghost, int *left_ghost);
void afficher_grille_globale(int taille, int nb_procs, int rank,
                             int local_rows, int local_cols, int *local_grille);
void init_rand_seq(int taille);
int tire_alea_seq(double proba, int x, int y, int taille);
void free_rand_seq();
void afficher_grille(int taille, int *grille, int jour);
void initialiser_grille_seq(int taille, int *grille, int nb_infectes);
int update_xy_seq(int taille, int *grille, int *temps_infection, int x, int y);
int *simuler_propagation_seq(int taille, int *grille, int nb_jours);

// Tire un aléa thread-safe avec rand_r
int tire_alea(double proba, unsigned *seed_ptr) {
    return ((double)rand_r(seed_ptr)/RAND_MAX < proba);
}

// Met à jour l'état d'une cellule en tenant compte des voisins.
int update_cell(int taille,
               int gx, int gy,
               int start_x, int start_y,
               int local_rows, int local_cols,
               int *local_grille,
               int *temps_infection,
               unsigned *local_seeds,
               int *top_ghost,     // top_ghost[local_cols] si existe
               int *left_ghost)    // left_ghost[local_rows] si existe
{
    int lx = gx - start_x;
    int ly = gy - start_y;
    int state = local_grille[lx * local_cols + ly];

    if (state == INFECTE) {
        temps_infection[lx * local_cols + ly]++;
        if (temps_infection[lx * local_cols + ly] >= DUREE_INFECTION &&
            tire_alea(PROBABILITE_GUERISON, &local_seeds[lx * local_cols + ly])) {
            return GUERI;
        }
    } else if (state == SAIN) {
        // Compte voisins infectés
        int directions[4][2] = {{-1,0},{1,0},{0,-1},{0,1}};
        int voisins_infectes = 0;
        for (int d=0; d<4; d++) {
            int nx = gx + directions[d][0];
            int ny = gy + directions[d][1];
            if (nx < 0 || nx >= taille || ny < 0 || ny >= taille) {
                // En dehors de la grille globale
                continue;
            }

            if (nx >= start_x && nx < start_x + local_rows &&
                ny >= start_y && ny < start_y + local_cols) {
                // Voisin local
                int nlx = nx - start_x;
                int nly = ny - start_y;
                if (local_grille[nlx * local_cols + nly] == INFECTE) {
                    voisins_infectes++;
                }
            } else {
                // Le voisin est dans une ghost cell ?
                if (nx < start_x && top_ghost != NULL && nx == start_x - 1) {
                    // Voisin au-dessus
                    int rel_y = ny - start_y;
                    if (rel_y >= 0 && rel_y < local_cols && top_ghost[rel_y] == INFECTE) {
                        voisins_infectes++;
                    }
                } else if (ny < start_y && left_ghost != NULL && ny == start_y - 1) {
                    // Voisin à gauche
                    int rel_x = nx - start_x;
                    if (rel_x >= 0 && rel_x < local_rows && left_ghost[rel_x] == INFECTE) {
                        voisins_infectes++;
                    }
                }
            }
        }

        if (voisins_infectes > 0) {
            double prob_infection = PROBABILITE_INFECTION * voisins_infectes;
            if (prob_infection > 1.0) prob_infection = 1.0;
            if (tire_alea(prob_infection, &local_seeds[lx * local_cols + ly])) {
                temps_infection[lx * local_cols + ly] = 1; // Commencer le suivi de l'infection
                return INFECTE;
            }
        }
    }
    return state;
}

// Affiche la grille globale
void afficher_grille_globale(int taille, int nb_procs, int rank,
                             int local_rows, int local_cols, int *local_grille)
{
    int p_sqrt = (int)sqrt(nb_procs);
    int local_size = local_rows * local_cols;

    // Rassembler toutes les données
    int *all_blocks = NULL;
    if (rank == 0) {
        all_blocks = malloc(taille * taille * sizeof(int));
        if (all_blocks == NULL) {
            fprintf(stderr, "Erreur d'allocation mémoire pour all_blocks.\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    MPI_Gather(local_grille, local_size, MPI_INT,
               all_blocks, local_size, MPI_INT,
               0, MPI_COMM_WORLD);

    if (rank == 0) {
        int block_size = taille / p_sqrt; // = local_rows
        int *global_data = malloc(taille * taille * sizeof(int));
        if (global_data == NULL) {
            fprintf(stderr, "Erreur d'allocation mémoire pour global_data.\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        for (int proc_id = 0; proc_id < nb_procs; proc_id++) {
            int px = proc_id / p_sqrt;
            int py = proc_id % p_sqrt;
            for (int i = 0; i < local_rows; i++) {
                for (int j = 0; j < local_cols; j++) {
                    int global_x = px * block_size + i;
                    int global_y = py * block_size + j;
                    global_data[global_x * taille + global_y] = all_blocks[proc_id * local_size + i * local_cols + j];
                }
            }
        }

        printf("Grille globale:\n");
        for (int i = 0; i < taille; i++) {
            for (int j = 0; j < taille; j++) {
                printf("%d", global_data[i * taille + j]);
            }
            printf("\n");
        }
        printf("\n");

        free(global_data);
        free(all_blocks);
    }
}

// Initialisation des graines pour la simulation séquentielle
void init_rand_seq(int taille)
{
    // Utiliser un nombre fixe ici pour générer la même séquence à chaque
    // exécution :
    unsigned seed_base = 42;
    rand_seeds_seq = malloc(taille * taille * sizeof(unsigned));
    if (rand_seeds_seq == NULL) {
        fprintf(stderr, "Erreur d'allocation mémoire pour rand_seeds_seq.\n");
        exit(1);
    }
    for(int i = 0; i < taille; i++)
        for (int j = 0; j < taille; j++)
            rand_seeds_seq[i * taille + j] = seed_base + i * taille + j;
}

// Tire un nombre aléatoire avec une probabilité passée en paramètre
int tire_alea_seq(double proba, int x, int y, int taille)
{
    return (((double)rand_r(&(rand_seeds_seq[x * taille + y])) / RAND_MAX) < proba);
}

// Libère la mémoire allouée pour les graines séquentielles
void free_rand_seq()
{
    free(rand_seeds_seq);
}

// Afficher la grille (format texte simple)
void afficher_grille(int taille, int *grille, int jour)
{
    printf("--------Jour %d-------\n", jour);
    for (int i = 0; i < taille; i++) {
        for (int j = 0; j < taille; j++) {
            printf("%d", grille[i * taille + j]);
        }
        printf("\n");
    }
    printf("\n");
}

// Initialisation de la grille séquentielle
void initialiser_grille_seq(int taille, int *grille, int nb_infectes)
{
    // Cellules saines
    for (int i = 0; i < taille * taille; i++)
        grille[i] = SAIN;

    // Infecter quelques cellules au hasard
    for (int i = 0; i < nb_infectes; i++)
    {
        int x = rand_r(&(rand_seeds_seq[0])) % taille;
        int y = rand_r(&(rand_seeds_seq[0])) % taille;
        grille[x * taille + y] = INFECTE;
    }
    #ifdef DEBUG
    // Affiche la grille de départ
    afficher_grille(taille, grille, 0);
    #endif
}

// Calcul de la nouvelle valeur en x,y pour la simulation séquentielle
int update_xy_seq(int taille, int *grille, int *temps_infection, int x, int y)
{
    if (grille[x * taille + y] == INFECTE)
    {
        // Gestion de la guérison
        temps_infection[x * taille + y]++;
        if (temps_infection[x * taille + y] >= DUREE_INFECTION &&
            tire_alea_seq(PROBABILITE_GUERISON, x, y, taille))
        {
            return GUERI;
        }
    }
    else if (grille[x * taille + y] == SAIN)
    {
        // Gestion de la propagation de l'épidémie

        // Compte le nombre de voisins infectés
        int directions[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
        int voisins_infectes = 0;
        for (int d = 0; d < 4; d++)
        {
            int nx = x + directions[d][0];
            int ny = y + directions[d][1];
            // Vérifie que le voisin est dans la grille et est infecté
            if (nx >= 0 && nx < taille && ny >= 0 && ny < taille) {
                if (grille[nx * taille + ny] == INFECTE) {
                    voisins_infectes++;
                }
            }
        }
        // Tente d'infecter la cellule (0 chance si voisins_infectes == 0)
        if (voisins_infectes > 0) {
            double prob_infection = PROBABILITE_INFECTION * voisins_infectes;
            if (prob_infection > 1.0) prob_infection = 1.0;
            if (tire_alea_seq(prob_infection, x, y, taille)) {
                temps_infection[x * taille + y] = 1; // Commencer le suivi de l'infection
                return INFECTE;
            }
        }
    }
    // Sinon, ne change pas l'état de cette cellule
    return grille[x * taille + y];
}

// Fonction de simulation principale pour la version séquentielle
int *simuler_propagation_seq(int taille, int *grille, int nb_jours)
{
    // Faire une copie pour calculer une nouvelle grille à chaque étape
    int *grille_copie = malloc(sizeof(int) * taille * taille);
    if (grille_copie == NULL) {
        fprintf(stderr, "Erreur d'allocation mémoire pour grille_copie_seq.\n");
        exit(1);
    }

    // Pour gérer la guérison éventuelle
    int *temps_infection = calloc(taille * taille, sizeof(int));
    if (temps_infection == NULL) {
        fprintf(stderr, "Erreur d'allocation mémoire pour temps_infection_seq.\n");
        free(grille_copie);
        exit(1);
    }

    // Boucle de temps
    for (int jour = 1; jour <= nb_jours; jour++)
    {
        // Met à jour la copie de la grille
        for (int x = 0; x < taille; x++) {
            for (int y = 0; y < taille; y++) {
                grille_copie[x * taille + y] = update_xy_seq(taille, grille, temps_infection, x, y);
            }
        }

        // Échange de grille et grille_copie pour le calcul du prochain jour
        int *tmp = grille;
        grille = grille_copie;
        grille_copie = tmp;

        #ifdef DEBUG
        // Affichage de la grille pour le jour actuel si DEBUG est défini
        afficher_grille(taille, grille, jour);
        #endif
    }

    return grille;
}
int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, nb_procs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nb_procs);

    int p_sqrt = (int)sqrt(nb_procs);
    if (p_sqrt * p_sqrt != nb_procs) {
        if (rank == 0) {
            fprintf(stderr, "Le nombre de processus doit être un carré parfait.\n");
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int taille = 8;
    int nb_infectes_initial = 3;
    int nb_jours = 10;

    if (argc == 4) {
        taille = atoi(argv[1]);
        nb_infectes_initial = atoi(argv[2]);
        nb_jours = atoi(argv[3]);
    }
    if ((argc != 1 && argc != 4) || taille <= 0) {
        if (rank == 0) {
            fprintf(stderr, "%s [taille_grille nb_infectes_initial nb_jours]\n", argv[0]);
        }
        MPI_Finalize();
        exit(1);
    }

    if (rank == 0) {
        fprintf(stderr, "Calcul de la propagation\n[taille=%d, nb_infectes_initial=%d, nb_jours=%d]\n",
                taille, nb_infectes_initial, nb_jours);
    }

    if (taille % p_sqrt != 0) {
        if (rank == 0) {
            fprintf(stderr, "La taille doit être divisible par sqrt(nb_procs) pour simplifier.\n");
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int local_rows = taille / p_sqrt;
    int local_cols = taille / p_sqrt;

    int px = rank / p_sqrt;
    int py = rank % p_sqrt;

    int start_x = px * local_rows;
    int start_y = py * local_cols;

    // Initialisation du générateur global sur le rank=0
    unsigned *global_rand_seeds = NULL; // Initialisation à NULL
    if (rank == 0) {
        unsigned seed_base = 42;
        global_rand_seeds = malloc(taille * taille * sizeof(unsigned));
        if (global_rand_seeds == NULL) {
            fprintf(stderr, "Erreur d'allocation mémoire pour global_rand_seeds.\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        for (int i = 0; i < taille * taille; i++) {
            global_rand_seeds[i] = seed_base + i;
        }
    }

    // Distribution des graines
    int local_size = local_rows * local_cols;
    unsigned *local_seeds = malloc(local_size * sizeof(unsigned));
    if (local_seeds == NULL) {
        fprintf(stderr, "Erreur d'allocation mémoire pour local_seeds.\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    MPI_Scatter(global_rand_seeds, local_size, MPI_UNSIGNED,
                local_seeds, local_size, MPI_UNSIGNED,
                0, MPI_COMM_WORLD);

    if (rank == 0) {
        free(global_rand_seeds);
    }

    // Allocation grille locale
    int *local_grille = malloc(local_rows * local_cols * sizeof(int));
    if (local_grille == NULL) {
        fprintf(stderr, "Erreur d'allocation mémoire pour local_grille.\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int *temps_infection = calloc(local_rows * local_cols, sizeof(int));
    if (temps_infection == NULL) {
        fprintf(stderr, "Erreur d'allocation mémoire pour temps_infection.\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // Initialisation de la grille globale sur rank=0, puis distribution
    // Simultanément, conserver une copie de la grille initiale pour la simulation séquentielle
    int *grille_initiale_seq = NULL;
    if (rank == 0) {
        // Initialisation de la grille globale
        int *global_grille = malloc(taille * taille * sizeof(int));
        if (global_grille == NULL) {
            fprintf(stderr, "Erreur d'allocation mémoire pour global_grille.\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        for (int i = 0; i < taille * taille; i++)
            global_grille[i] = SAIN;

        // Infecter quelques cellules
        srand(42); // Initialiser le générateur de nombres aléatoires
        for (int k = 0; k < nb_infectes_initial; k++) {
            int x = rand() % taille;
            int y = rand() % taille;
            global_grille[x * taille + y] = INFECTE;
        }
        grille_initiale_seq = malloc(taille * taille * sizeof(int));
        memcpy(grille_initiale_seq, global_grille, taille * taille * sizeof(int));
        // Scatter la grille aux processus MPI
        MPI_Scatter(global_grille, local_size, MPI_INT,
                    local_grille, local_size, MPI_INT,
                    0, MPI_COMM_WORLD);
    }
    else {
        // Scatter la grille aux autres processus MPI
        MPI_Scatter(NULL, 0, MPI_INT,
                    local_grille, local_size, MPI_INT,
                    0, MPI_COMM_WORLD);
    }

    // Initialiser 'temps_infection' localement basé sur 'local_grille'
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < local_rows * local_cols; i++) {
        if (local_grille[i] == INFECTE) {
            temps_infection[i] = 1;
        }
        else {
            temps_infection[i] = 0;
        }
    }

    // Synchroniser avant de commencer la simulation parallèle
    MPI_Barrier(MPI_COMM_WORLD);
    double t0_parallel = MPI_Wtime();

    // Ghost arrays
    int *top_ghost = NULL;
    int *left_ghost = NULL;

    // Allocation d'un buffer pour la grille copiée une seule fois
    int *grille_copie = malloc(local_rows * local_cols * sizeof(int));
    if (grille_copie == NULL) {
        fprintf(stderr, "Erreur d'allocation mémoire pour grille_copie.\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // Simulation parallèle sur nb_jours jours
    for (int jour = 1; jour <= nb_jours; jour++) {
        // Libérer et réallouer les ghosts à chaque jour pour simplifier
        if (top_ghost) { free(top_ghost); top_ghost = NULL; }
        if (left_ghost) { free(left_ghost); left_ghost = NULL; }

        // Réception des dépendances
        if (px > 0) {
            top_ghost = malloc(local_cols * sizeof(int));
            if (top_ghost == NULL) {
                fprintf(stderr, "Erreur d'allocation mémoire pour top_ghost.\n");
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            MPI_Recv(top_ghost, local_cols, MPI_INT, (px - 1) * p_sqrt + py,
                     0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }

        if (py > 0) {
            left_ghost = malloc(local_rows * sizeof(int));
            if (left_ghost == NULL) {
                fprintf(stderr, "Erreur d'allocation mémoire pour left_ghost.\n");
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            MPI_Recv(left_ghost, local_rows, MPI_INT, px * p_sqrt + (py - 1),
                     1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }

        // Calcul du jour avec OpenMP parallélisé
        #pragma omp parallel for collapse(2) schedule(static)
        for (int i = 0; i < local_rows; i++) {
            for (int j = 0; j < local_cols; j++) {
                int gx = start_x + i;
                int gy = start_y + j;
                grille_copie[i * local_cols + j] = update_cell(taille, gx, gy,
                                                              start_x, start_y,
                                                              local_rows, local_cols,
                                                              local_grille, temps_infection,
                                                              local_seeds,
                                                              top_ghost, left_ghost);
            }
        }

        // Échanger les grilles pour la prochaine itération
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < local_rows * local_cols; i++) {
            local_grille[i] = grille_copie[i];
        }

        // Envoi des frontières
        // Frontière droite (si py < p_sqrt-1)
        if (py < p_sqrt - 1) {
            // Collect the last column into a buffer
            int *right_buffer = malloc(local_rows * sizeof(int));
            if (right_buffer == NULL) {
                fprintf(stderr, "Erreur d'allocation mémoire pour right_buffer.\n");
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            for (int i = 0; i < local_rows; i++) {
                right_buffer[i] = local_grille[i * local_cols + (local_cols - 1)];
            }
            MPI_Send(right_buffer, local_rows, MPI_INT,
                     px * p_sqrt + (py + 1), 1, MPI_COMM_WORLD);
            free(right_buffer);
        }

        // Frontière bas (si px < p_sqrt-1)
        if (px < p_sqrt - 1) {
            // The last row is contiguous, can send directly
            MPI_Send(&local_grille[(local_rows - 1) * local_cols], local_cols, MPI_INT,
                     (px + 1) * p_sqrt + py, 0, MPI_COMM_WORLD);
        }

        // Libérer les ghosts après les envois
        if (top_ghost) { free(top_ghost); top_ghost = NULL; }
        if (left_ghost) { free(left_ghost); left_ghost = NULL; }
    }

    double t1_parallel = MPI_Wtime();

    // Rassembler et afficher la grille finale parallèle
    int *final_grid_parallele = NULL;
    if (rank == 0) {
        final_grid_parallele = malloc(taille * taille * sizeof(int));
        if (final_grid_parallele == NULL) {
            fprintf(stderr, "Erreur d'allocation mémoire pour final_grid_parallele.\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    MPI_Gather(local_grille, local_size, MPI_INT,
               final_grid_parallele, local_size, MPI_INT,
               0, MPI_COMM_WORLD);

    // Simulation séquentielle sur le rang 0
    int *grille_seq_finale = NULL;
    double t0_seq, t1_seq;
    if (rank == 0) {
        // Initialiser les graines séquentielles
        init_rand_seq(taille);

        // Initialiser la grille séquentielle avec la grille initiale
        int *grille_seq = malloc(taille * taille * sizeof(int));
        if (grille_seq == NULL) {
            fprintf(stderr, "Erreur d'allocation mémoire pour grille_seq.\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        memcpy(grille_seq, grille_initiale_seq, taille * taille * sizeof(int));

        // Démarrer le chronomètre séquentiel
        t0_seq = MPI_Wtime();

        // Exécuter la simulation séquentielle
        grille_seq_finale = simuler_propagation_seq(taille, grille_seq, nb_jours);

        // Arrêter le chronomètre séquentiel
        t1_seq = MPI_Wtime();

        free(grille_seq);
        free_rand_seq();
    }

    // Comparer les grilles finale parallèle et séquentielle
    if (rank == 0) {
        // Afficher les temps d'exécution
        printf("Temps simulation parallèle : %lf s\n", t1_parallel - t0_parallel);
        printf("Temps simulation séquentielle : %lf s\n", t1_seq - t0_seq);

        // Optionnel : Afficher les grilles finales pour des petites tailles
        if(taille <= 40){
            printf("Grille finale parallèle:\n");
            for(int i=0; i<taille; i++) {
                for(int j=0; j<taille; j++) {
                    printf("%d", final_grid_parallele[i * taille + j]);
                }
                printf("\n");
            }
            printf("\n");
        }
    }

    // Libération de la mémoire allouée
    free(grille_copie);
    free(local_grille);
    free(local_seeds);
    free(temps_infection);

    MPI_Finalize();
    return 0;
}

