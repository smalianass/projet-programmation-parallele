#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <mpi.h>
#include <omp.h>

// Paramètres épidémie
#define PROBABILITE_INFECTION 0.05
#define DUREE_INFECTION 7
#define PROBABILITE_GUERISON 0.1

#define SAIN 0
#define INFECTE 1
#define GUERI 2
// variable globale pour ne pas s'embêter
unsigned *rand_seeds;

// initialisation du générateur de nombres aléatoires
void init_rand(int taille)
{
  // utiliser un nombre fixe ici pour générer la même séquence à chaque
  // exécution :
  unsigned seed_base = 42;
  // sinon, utiliser un truc comme ça :
  // int seed_base = time(NULL) + getpid();

  rand_seeds = malloc(taille * taille * sizeof(unsigned));
  for(int i=0; i<taille; i++)
    for (int j = 0; j < taille; j++)
      rand_seeds[i*taille+j] = seed_base + i*taille + j;
}

// tire un nombre aléatoire avec une probabilité passée en paramètre
// la fonction prend les coordonnées (x,y) en paramètre pour utiliser le
// seed spécifique de chaque cellule.
// renvoie True si tirage([0,1]) < proba.
int tire_aleea(double proba, int x, int y, int taille)
{
  return (((double)rand_r(&(rand_seeds[x*taille+y])) / RAND_MAX) < proba);
}

// libère la mémoire
void free_rand()
{
  free(rand_seeds);
}

// --------------------------------------------------------------------------
// Fonctions utilitaires
// Inutile de les modifier.

// Afficher la grille (format texte simple)
void afficher_grille(int taille, int (*grille)[taille], int jour)
{
  printf("--------Jour %d-------\n", jour);
  for (int i = 0; i < taille; i++) {
    for (int j = 0; j < taille; j++) {
      printf("%d", grille[i][j]);
    }
    printf("\n");
  }
  printf("\n");
}

// Initialisation de la grille
void initialiser_grille(int taille, int (*grille)[taille], int nb_infectes)
{
  // Cellules saines
  for (int i = 0; i < taille; i++)
    for (int j = 0; j < taille; j++)
      grille[i][j] = SAIN;

  // Infecter quelques cellules au hasard
  for (int i = 0; i < nb_infectes; i++)
  {
    // un seul processus (celui qui calcule grille[0][0]) est supposé faire ça
    // car j'utilise le seed de (0,0).
    int x = rand_r(&(rand_seeds[0])) % taille;
    int y = rand_r(&(rand_seeds[0])) % taille;
    grille[x][y] = INFECTE;
  }
  #ifdef DEBUG
  // affiche la grille de départ
  afficher_grille(taille, grille, 0);
  #endif
}

// --------------------------------------------------------------------------
// Simulation de la propagation

// Calcul de la nouvelle valeur en x,y
int update_xy(int taille, int (*grille)[taille], int (*temps_infection)[taille],
              int x, int y)
{
  if (grille[x][y] == INFECTE)
  {
    // Gestion de la guérison
    temps_infection[x][y]++;
    if (temps_infection[x][y] >= DUREE_INFECTION &&
        tire_aleea(PROBABILITE_GUERISON, x, y, taille))
    {
      return GUERI;
    }
  }
  else if (grille[x][y] == SAIN)
  {
    // Gestion de la propagation de l'épidémie

    // compte le nombre de voisins infectés
    int directions[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
    int voisins_infectes = 0;
    for (int d = 0; d < 4; d++)
    {
      int nx = x + directions[d][0];
      int ny = y + directions[d][1];
      // Vérifie que le voisin est dans la grille et est infecté
      if (nx >= 0 && nx < taille && ny >= 0 && ny < taille) {
        if (grille[nx][ny] == INFECTE) {
          voisins_infectes++;
        }
      }
    }
    // tente d'infecter la cellule (0 chance si voisins_infectes==0)
    if (tire_aleea(PROBABILITE_INFECTION * voisins_infectes, x, y, taille)) {
      return INFECTE;
    }
  }
  // sinon, ne change pas l'état de cette cellule
  return grille[x][y];
}


// Fonction de simulation principale
// C'est cette fonction qui doit être parallélisée !
void *simuler_sequencielle(int taille, int (*grille)[taille], int nb_jours)
{
  // faire une copie pour calculer une nouvelle grille à chaque étape
  // équivalent à : int grille_copie[taille][taille], mais alloué dynamiquement,
  // et grille_copie est un pointeur :
  int (*grille_copie)[taille] = malloc(sizeof(int) * taille * taille);

  // pour gérer la guérison éventuelle
  // allocation idem. Calloc pour initialiser à 0.
  int (*temps_infection)[taille] = calloc(taille * taille, sizeof(int));

  // boucle de temps
  for (int jour = 1; jour <= nb_jours; jour++)
  {
    // met à jour la copie de la grille
    for (int x = 0; x < taille; x++) {
      for (int y = 0; y < taille; y++) {
        grille_copie[x][y] = update_xy(taille, grille, temps_infection, x, y);
      }
    }

    // échange de grille et grille_copie pour le calcul du prochain jour :
    int (*tmp)[taille] = grille;
    grille = grille_copie;
    grille_copie = tmp;

    // Affichage de la grille pour le jour actuel si DEBUG est défini,
    // Compiler avec l'option -DDEBUG pour l'activer.
    // On peut aussi en afficher quelques-uns en décommentant la ligne if()
    #ifdef DEBUG
    // if(!(jour&0xF))
      afficher_grille(taille, grille, jour);
    #endif
  }

  free(grille_copie);
  free(temps_infection);

  return grille;
}

// Variables globales non nécessaires, tout est distribué.
// Mais on en a besoin pour initialiser sur le rang 0.
static unsigned *global_rand_seeds = NULL;

// Tire un aléa thread-safe avec rand_r
int tire_alea(double proba, int gx, int gy,
              int taille,
              unsigned *local_seeds,
              int start_x, int start_y,
              int local_rows, int local_cols)
{
    int lx = gx - start_x;
    int ly = gy - start_y;
    unsigned *seed_ptr = &local_seeds[lx*local_cols + ly];
    return ((double)rand_r(seed_ptr)/RAND_MAX < proba);
}

// Met à jour l'état d'une cellule en tenant compte des voisins.
int update_cell(int taille,
                int gx, int gy,
                int start_x, int start_y,
                int local_rows, int local_cols,
                int (*local_grille)[local_cols],
                int (*temps_infection)[local_cols],
                unsigned *local_seeds,
                int *top_ghost,     // top_ghost[local_cols] si existe
                int *left_ghost)    // left_ghost[local_rows] si existe
{
    int lx = gx - start_x;
    int ly = gy - start_y;
    int state = local_grille[lx][ly];

    if (state == INFECTE) {
        temps_infection[lx][ly]++;
        if (temps_infection[lx][ly] >= DUREE_INFECTION &&
            tire_alea(PROBABILITE_GUERISON, gx, gy, taille,
                      local_seeds, start_x, start_y, local_rows, local_cols)) {
            return GUERI;
        }
    } else if (state == SAIN) {
        // Compte voisins infectés
        int directions[4][2] = {{-1,0},{1,0},{0,-1},{0,1}};
        int voisins_infectes = 0;
        for (int d=0; d<4; d++) {
            int nx = gx + directions[d][0];
            int ny = gy + directions[d][1];
            if (nx<0 || nx>=taille || ny<0 || ny>=taille) {
                // En dehors de la grille globale
                continue;
            }

            if (nx >= start_x && nx < start_x+local_rows &&
                ny >= start_y && ny < start_y+local_cols) {
                // voisin local
                int nlx = nx - start_x;
                int nly = ny - start_y;
                if (local_grille[nlx][nly] == INFECTE) {
                    voisins_infectes++;
                }
            } else {
                // Le voisin est dans une ghost cell ?
                if (nx == start_x-1 && top_ghost != NULL && ny >= start_y && ny < start_y+local_cols) {
                    int rel_y = ny - start_y;
                    if (rel_y >=0 && rel_y < local_cols && top_ghost[rel_y] == INFECTE) {
                        voisins_infectes++;
                    }
                } else if (ny == start_y-1 && left_ghost != NULL && nx >= start_x && nx < start_x+local_rows) {
                    int rel_x = nx - start_x;
                    if (rel_x>=0 && rel_x<local_rows && left_ghost[rel_x] == INFECTE) {
                        voisins_infectes++;
                    }
                }
            }
        }

        if (voisins_infectes > 0 &&
            tire_alea(PROBABILITE_INFECTION*voisins_infectes, gx, gy, taille,
                      local_seeds, start_x, start_y, local_rows, local_cols)) {
            return INFECTE;
        }
    }
    return state;
}

// Affiche la grille globale
void afficher_grille_globale(int taille, int used_size, int used_rank,
                             int p_sqrt,
                             int local_rows, int local_cols,
                             int (*local_grille)[local_cols],
                             MPI_Comm used_comm)
{
    int local_size = local_rows*local_cols;

    // Rassembler toutes les données
    int *all_blocks = NULL;
    if (used_rank == 0) {
        all_blocks = malloc(taille*taille*sizeof(int));
    }

    int *local_buf = malloc(local_size*sizeof(int));
    for (int i=0; i<local_rows; i++) {
        for (int j=0; j<local_cols; j++) {
            local_buf[i*local_cols+j] = local_grille[i][j];
        }
    }

    MPI_Gather(local_buf, local_size, MPI_INT,
               all_blocks, local_size, MPI_INT,
               0, used_comm);

    free(local_buf);
    if (used_rank == 0) {
        int block_size = local_rows; 
        int (*global_data)[taille] = malloc(taille*taille*sizeof(int));
        for (int proc_id=0; proc_id<used_size; proc_id++) {
            int px = proc_id / p_sqrt;
            int py = proc_id % p_sqrt;
            for (int i=0; i<local_rows; i++) {
                for (int j=0; j<local_cols; j++) {
                    global_data[px*block_size + i][py*block_size + j] =
                        all_blocks[proc_id*local_size + i*local_cols + j];
                }
            }
        }
        if (taille<40) {
            printf("Grille globale:\n");
            for (int i=0; i<taille; i++) {
                for (int j=0; j<taille; j++) {
                    printf("%d", global_data[i][j]);
                }
                printf("\n");
            }
            printf("\n");
        }

        free(global_data);
        free(all_blocks);
    }
}


int main(int argc, char **argv)
{
    int taille = 8;
    int nb_infectes_initial = 3;
    int nb_jours = 10;

    if (argc == 4) {
        taille = atoi(argv[1]);
        nb_infectes_initial = atoi(argv[2]);
        nb_jours = atoi(argv[3]);
    }    
    MPI_Init(&argc, &argv);
    int world_rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    if(world_rank==0){
      int (*grille)[taille] = malloc(taille * taille * sizeof(int));

  // Initialisation nombres aléatoires
  // attention, j'utilise rand_r pour être thread-safe, et un tableau de
  // seeds global alloué ici. Chaque cellule a son RNG privé.
     init_rand(taille);

  // initialise la grille
    initialiser_grille(taille, grille, nb_infectes_initial);
     clock_t start=clock();
     grille = simuler_sequencielle(taille, grille, nb_jours);
      clock_t end=clock();
      double time_sequenciel=(double)(end-start)/CLOCKS_PER_SEC;
      printf("temps d'execution sequenciel %f secondes\n", time_sequenciel);
      free(grille);
      free_rand();
     }
    // Calcul du plus grand carré parfait ≤ world_size
    int p_sqrt = (int)floor(sqrt(world_size));
    int used_procs = p_sqrt * p_sqrt;

    // Création d'un sous-communicateur
    MPI_Comm used_comm;
    if (world_rank < used_procs) {
        MPI_Comm_split(MPI_COMM_WORLD, 0, world_rank, &used_comm);
    } else {
        MPI_Comm_split(MPI_COMM_WORLD, MPI_UNDEFINED, world_rank, &used_comm);
    }

    // Les processus inutilisés quittent immédiatement
    if (world_rank >= used_procs) {
        MPI_Finalize();
        return 0;
    }

    int used_rank, used_size;
    MPI_Comm_rank(used_comm, &used_rank);
    MPI_Comm_size(used_comm, &used_size);
    if ((argc!=1 && argc!=4) || taille<=0) {
        if (used_rank==0) {
            fprintf(stderr, "%s [taille_grille nb_infectes_initial nb_jours]\n", argv[0]);
        }
        MPI_Finalize();
        return 1;
    }

    if (used_rank == 0) {
        fprintf(stderr, "Calcul de la propagation\n[taille=%d, nb_infectes_initial=%d, nb_jours=%d]\n",
                taille, nb_infectes_initial, nb_jours);
    }

    if (taille % p_sqrt != 0) {
        if (used_rank==0) {
            fprintf(stderr, "La taille doit être divisible par %d.\n", p_sqrt);
        }
        MPI_Finalize();
        return 1;
    }

    int local_rows = taille / p_sqrt;
    int local_cols = taille / p_sqrt;

    int px = used_rank / p_sqrt;
    int py = used_rank % p_sqrt;

    int start_x = px*local_rows;
    int start_y = py*local_cols;

    // Initialisation du générateur global sur le used_rank=0
    if (used_rank == 0) {
        unsigned seed_base = 42;
        global_rand_seeds = malloc(taille*taille*sizeof(unsigned));
        for (int i=0; i<taille; i++)
            for (int j=0; j<taille; j++)
                global_rand_seeds[i*taille+j] = seed_base + i*taille + j;
    }

    int local_size = local_rows*local_cols;
    unsigned *local_seeds = malloc(local_size*sizeof(unsigned));

    // Répartition des graines
    {
        if (used_rank == 0) {
            int *sendcounts = malloc(used_size*sizeof(int));
            int *displs = malloc(used_size*sizeof(int));
            for (int pid=0; pid<used_size; pid++) {
                sendcounts[pid] = local_size;
            }
            displs[0] = 0;
            for (int pid=1; pid<used_size; pid++) {
                displs[pid] = displs[pid-1] + local_size;
            }
            MPI_Scatterv(global_rand_seeds, sendcounts, displs, MPI_UNSIGNED,
                         local_seeds, local_size, MPI_UNSIGNED,
                         0, used_comm);
            free(sendcounts);
            free(displs);
            free(global_rand_seeds);
        } else {
            MPI_Scatterv(NULL, NULL, NULL, MPI_UNSIGNED,
                         local_seeds, local_size, MPI_UNSIGNED,
                         0, used_comm);
        }
    }

    // Allocation grille locale
    int (*local_grille)[local_cols] = malloc(local_rows*local_cols*sizeof(int));
    int (*temps_infection)[local_cols] = calloc(local_rows*local_cols, sizeof(int));

    // Initialisation de la grille globale sur used_rank=0, puis distribution
    if (used_rank == 0) {
        int (*global_grille)[taille] = malloc(taille*taille*sizeof(int));
        for (int i=0; i<taille; i++)
            for (int j=0; j<taille; j++)
                global_grille[i][j] = SAIN;

        srand(42);
        for (int k=0; k<nb_infectes_initial; k++) {
            int x = rand() % taille;
            int y = rand() % taille;
            global_grille[x][y] = INFECTE;
        }
        int *grille_seq_finale = NULL;
        double t0_seq, t1_seq;

        int *sendcounts = malloc(used_size*sizeof(int));
        int *displs = malloc(used_size*sizeof(int));
        for (int pid=0; pid<used_size; pid++) {
            sendcounts[pid] = local_size;
        }
        displs[0] = 0;
        for (int pid=1; pid<used_size; pid++) {
            displs[pid] = displs[pid-1] + local_size;
        }

        int *global_array = malloc(taille*taille*sizeof(int));
        for (int i=0; i<taille; i++)
            for (int j=0; j<taille; j++)
                global_array[i*taille+j] = global_grille[i][j];

        MPI_Scatterv(global_array, sendcounts, displs, MPI_INT,
                     &local_grille[0][0], local_size, MPI_INT,
                     0, used_comm);
        free(global_array);
        free(global_grille);
        free(sendcounts);
        free(displs);
    } else {
        MPI_Scatterv(NULL, NULL, NULL, MPI_INT,
                     &local_grille[0][0], local_size, MPI_INT,
                     0, used_comm);
    }

    MPI_Barrier(used_comm);
    double t0 = MPI_Wtime();

    // Ghost arrays
    int *top_ghost = NULL;
    int *left_ghost = NULL;

    for (int jour=1; jour<=nb_jours; jour++) {
        if (top_ghost) { free(top_ghost); top_ghost=NULL; }
        if (left_ghost) { free(left_ghost); left_ghost=NULL; }

        // Réception des dépendances
        if (px > 0) {
            top_ghost = malloc(local_cols*sizeof(int));
            MPI_Recv(top_ghost, local_cols, MPI_INT, (px-1)*p_sqrt + py,
                     0, used_comm, MPI_STATUS_IGNORE);
        }

        if (py > 0) {
            left_ghost = malloc(local_rows*sizeof(int));
            MPI_Recv(left_ghost, local_rows, MPI_INT, px*p_sqrt+(py-1),
                     1, used_comm, MPI_STATUS_IGNORE);
        }

        int (*grille_copie)[local_cols] = malloc(local_rows*local_cols*sizeof(int));

        // Parallélisation OpenMP de la boucle de mise à jour
        #pragma omp parallel for collapse(2)
        for (int i=0; i<local_rows; i++) {
            for (int j=0; j<local_cols; j++) {
                int gx = start_x + i;
                int gy = start_y + j;
                grille_copie[i][j] = update_cell(taille, gx, gy,
                                                 start_x, start_y,
                                                 local_rows, local_cols,
                                                 local_grille, temps_infection,
                                                 local_seeds,
                                                 top_ghost, left_ghost);
            }
        }

        {
            int (*tmp)[local_cols] = local_grille;
            local_grille = grille_copie;
            grille_copie = tmp;
            free(grille_copie);
        }

        // Envoi des frontières à droite
        if (py < p_sqrt-1) {
            int *frontiere_droite = malloc(local_rows*sizeof(int));
            for (int i=0; i<local_rows; i++) {
                frontiere_droite[i] = local_grille[i][local_cols-1];
            }
            MPI_Send(frontiere_droite, local_rows, MPI_INT,
                     px*p_sqrt+(py+1), 1, used_comm);
            free(frontiere_droite);
        }

        // Envoi des frontières en bas
        if (px < p_sqrt-1) {
            int *frontiere_bas = malloc(local_cols*sizeof(int));
            for (int j=0; j<local_cols; j++) {
                frontiere_bas[j] = local_grille[local_rows-1][j];
            }
            MPI_Send(frontiere_bas, local_cols, MPI_INT,
                     (px+1)*p_sqrt+py, 0, used_comm);
            free(frontiere_bas);
        }

        if (top_ghost) { free(top_ghost); top_ghost = NULL; }
        if (left_ghost) { free(left_ghost); left_ghost = NULL; }
    }

    double t1 = MPI_Wtime();

    if (used_rank == 0) {
        fprintf(stderr, "Temps simulation : %lf s\n", t1-t0);
    }

    afficher_grille_globale(taille, used_size, used_rank, p_sqrt,
                            local_rows, local_cols, local_grille, used_comm);

    free(local_grille);
    free(local_seeds);
    free(temps_infection);

    MPI_Finalize();
    return 0;
}
