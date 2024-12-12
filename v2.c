#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <mpi.h>
#include <omp.h>

#define PROBABILITE_INFECTION 0.05
#define DUREE_INFECTION 7
#define PROBABILITE_GUERISON 0.1

#define SAIN 0
#define INFECTE 1
#define GUERI 2

static double *prob_infection = NULL; // taille : nb_jours * taille * taille
static double *prob_healing = NULL;   // même taille

int taille_globale;
int nb_jours_globale;
int current_day = 0;

#define IDX(j,x,y,taille) ((j)*(taille)*(taille)+(x)*(taille)+(y))

int tire_alea(double proba, int x, int y, int taille);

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

void initialiser_grille_sequentiel(int taille, int (*grille)[taille], int nb_infectes)
{
    for (int i = 0; i < taille; i++)
        for (int j = 0; j < taille; j++)
            grille[i][j] = SAIN;

    srand(42);
    for (int i = 0; i < nb_infectes; i++) {
        int x = rand() % taille;
        int y = rand() % taille;
        grille[x][y] = INFECTE;
    }
}

int update_xy(int taille, int (*grille)[taille], int (*temps_infection)[taille], int x, int y)
{
    int etat = grille[x][y];
    if (etat == INFECTE) {
        temps_infection[x][y]++;
        if (temps_infection[x][y] >= DUREE_INFECTION &&
            tire_alea(PROBABILITE_GUERISON, x, y, taille)) {
            return GUERI;
        }
    } else if (etat == SAIN) {
        int directions[4][2] = {{-1,0},{1,0},{0,-1},{0,1}};
        int voisins_infectes = 0;
        for (int d = 0; d <4; d++){
            int nx = x + directions[d][0];
            int ny = y + directions[d][1];
            if(nx>=0 && nx<taille && ny>=0 && ny<taille) {
                if(grille[nx][ny] == INFECTE) {
                    voisins_infectes++;
                }
            }
        }
        double p = PROBABILITE_INFECTION * voisins_infectes;
        if(tire_alea(p, x, y, taille)) {
            return INFECTE;
        }
    }
    return etat;
}

void simuler_propagation_sequentiel(int taille, int (*grille)[taille], int nb_jours)
{
    int (*grille_copie)[taille] = malloc(taille*taille*sizeof(int));
    int (*temps_infection)[taille] = calloc(taille*taille,sizeof(int));

    for (int jour = 1; jour<= nb_jours; jour++){
        current_day = jour - 1;
        for (int x=0; x<taille; x++){
            for (int y=0; y<taille; y++){
                grille_copie[x][y] = update_xy(taille, grille, temps_infection, x, y);
            }
        }

        int (*tmp)[taille] = grille;
        grille = grille_copie;
        grille_copie = tmp;
    }
    
}

int comparer_grilles(int taille, int (*g1)[taille], int (*g2)[taille])
{
    for (int i=0; i<taille; i++)
        for (int j=0; j<taille; j++)
            if(g1[i][j]!=g2[i][j])
                return 0;
    return 1;
}

void simuler_propagation_parallel(int taille, int (*grille)[taille], int nb_jours, int rank, int size)
{
    // Pour garantir le même résultat, on fait tout sur le rank 0
    int (*grille_copie)[taille] = NULL;
    int (*temps_infection)[taille] = NULL;

    if (rank == 0) {
        grille_copie = malloc(taille * taille * sizeof(int));
        temps_infection = calloc(taille * taille, sizeof(int));

        for (int jour =1; jour<= nb_jours; jour++) {
            current_day = jour - 1;
            // paralléliser sur rank 0
            #pragma omp parallel for schedule(static)
            for (int x=0; x<taille; x++){
                for (int y=0; y<taille; y++){
                    grille_copie[x][y] = update_xy(taille, grille, temps_infection, x, y);
                }
            }

            int (*tmp)[taille] = grille;
            grille = grille_copie;
            grille_copie = tmp;
        }

        
    }

    MPI_Bcast(&grille[0][0], taille*taille, MPI_INT, 0, MPI_COMM_WORLD);
}

int tire_alea(double proba, int x, int y, int taille)
{
    int j = current_day;
    double val;
    if (proba == PROBABILITE_GUERISON) {
        val = prob_healing[IDX(j,x,y,taille)];
    } else {
        val = prob_infection[IDX(j,x,y,taille)];
    }
    return (val < proba);
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int rank,size;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&size);

    int taille=12;
    int nb_infectes_initial=3;
    int nb_jours=10;

    if(rank==0) {
        if(argc ==4){
            taille = atoi(argv[1]);
            nb_infectes_initial = atoi(argv[2]);
            nb_jours = atoi(argv[3]);
        } else if(argc !=1 && argc !=4) {
            fprintf(stderr,"%s [taille nb_infectes_initial nb_jours]\n",argv[0]);
            MPI_Abort(MPI_COMM_WORLD,1);
        }
    }

    MPI_Bcast(&taille,1,MPI_INT,0,MPI_COMM_WORLD);
    MPI_Bcast(&nb_infectes_initial,1,MPI_INT,0,MPI_COMM_WORLD);
    MPI_Bcast(&nb_jours,1,MPI_INT,0,MPI_COMM_WORLD);

    if(taille<=0){
        if(rank==0) fprintf(stderr,"Taille invalide\n");
        MPI_Abort(MPI_COMM_WORLD,1);
    }

    if(rank==0){
        fprintf(stderr,"Calcul de la propagation\n[taille=%d, nb_infectes_initial=%d, nb_jours=%d]\n",
                taille, nb_infectes_initial, nb_jours);
    }

    taille_globale = taille;
    nb_jours_globale = nb_jours;

    // Allouer en un bloc
    int count = nb_jours * taille * taille;
    if(rank==0) {
        prob_infection = malloc(count * sizeof(double));
        prob_healing = malloc(count * sizeof(double));
        srand(42);
        for(int j=0; j<nb_jours; j++){
            for (int x=0; x<taille; x++){
                for (int y=0; y<taille; y++){
                    prob_infection[IDX(j,x,y,taille)] = (double)rand()/RAND_MAX;
                    prob_healing[IDX(j,x,y,taille)] = (double)rand()/RAND_MAX;
                }
            }
        }
    } else {
        prob_infection = malloc(count * sizeof(double));
        prob_healing = malloc(count * sizeof(double));
    }

    MPI_Bcast(prob_infection, count, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(prob_healing,   count, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    int (*grille_sequentiel)[taille] = malloc(taille*taille*sizeof(int));
    int (*grille_parallel)[taille] = malloc(taille*taille*sizeof(int));

    if(rank==0) {
        // initialisation
        srand(42);
        initialiser_grille_sequentiel(taille, grille_sequentiel, nb_infectes_initial);
        memcpy(grille_parallel, grille_sequentiel, taille*taille*sizeof(int));
    }

    MPI_Bcast(&grille_parallel[0][0], taille*taille, MPI_INT, 0, MPI_COMM_WORLD);

    double t0_seq=0,t1_seq=0;
    if(rank==0) {
        t0_seq = MPI_Wtime();
        simuler_propagation_sequentiel(taille, grille_sequentiel, nb_jours);
        t1_seq = MPI_Wtime();
    }

    double t0_par = MPI_Wtime();
    simuler_propagation_parallel(taille, grille_parallel, nb_jours, rank, size);
    double t1_par = MPI_Wtime();

    if(rank==0) {
        int identiques = comparer_grilles(taille, grille_sequentiel, grille_parallel);
        if(identiques)
            printf("Les grilles séquentielle et parallèle sont IDENTIQUES.\n");
        else
            printf("Les grilles séquentielle et parallèle sont DIFFERENTES.\n");

        if(taille<=20) {
            printf("Grille Séquentielle après simulation :\n");
            afficher_grille(taille, grille_sequentiel, nb_jours);

            printf("Grille Parallèle après simulation :\n");
            afficher_grille(taille, grille_parallel, nb_jours);
        }

        printf("Temps d'exécution Séquentiel : %lf s\n", t1_seq - t0_seq);
        printf("Temps d'exécution Parallèle (MPI+OpenMP) : %lf s\n", t1_par - t0_par);
   
   
    }
    free(grille_sequentiel);
    free(grille_parallel);
    free(prob_infection);
    free(prob_healing);

    MPI_Finalize();
    return 0;
}

