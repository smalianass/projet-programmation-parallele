#include "mpi.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

// row-major order
#define ind(i,j) (j)*(bx+2)+(i)

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int r, p;
  MPI_Comm comm = MPI_COMM_WORLD;
  MPI_Comm_rank(comm, &r);
  MPI_Comm_size(comm, &p);

  int n, niters, px, py;

  // Initialisation des paramètres (récupération des arguments)
  if (r == 0) {
      if (argc < 5) {
          printf("usage: stencil_mpi <n> <niters> <px> <py>\n");
          MPI_Finalize();
          exit(1);       
      }
      n = atoi(argv[1]);   // taille de la grille
      niters = atoi(argv[2]);   // nombre d'itérations
      px = atoi(argv[3]);   // nombre de processus dans la direction x
      py = atoi(argv[4]);   // nombre de processus dans la direction y

      if (px * py != p) MPI_Abort(comm, 1);   // vérification des processus
      if (n % py != 0) MPI_Abort(comm, 2);    // vérification des dimensions de la grille
      if (n % px != 0) MPI_Abort(comm, 3);

      int args[4] = {n, niters, px, py};
      MPI_Bcast(args, 4, MPI_INT, 0, comm);
  } else {
      int args[4];
      MPI_Bcast(args, 4, MPI_INT, 0, comm);
      n = args[0];
      niters = args[1];
      px = args[2];
      py = args[3];
  }

  // Détermination des dimensions locales
  int rx = r % px;
  int ry = r / px;
  int bx = n / px;  // taille de la sous-grille en x
  int by = n / py;  // taille de la sous-grille en y
  int offx = rx * bx;  // offset en x
  int offy = ry * by;  // offset en y

  // Déclaration des voisins
  int north = (ry - 1) * px + rx; if (ry - 1 < 0) north = MPI_PROC_NULL;
  int south = (ry + 1) * px + rx; if (ry + 1 >= py) south = MPI_PROC_NULL;
  int west = ry * px + rx - 1;     if (rx - 1 < 0) west = MPI_PROC_NULL;
  int east = ry * px + rx + 1;     if (rx + 1 >= px) east = MPI_PROC_NULL;

  // Allocation des tableaux pour les données locales et les buffers pour la communication
  double *aold = (double*)calloc(1, (bx + 2) * (by + 2) * sizeof(double)); // +2 pour les zones halo
  double *anew = (double*)calloc(1, (bx + 2) * (by + 2) * sizeof(double));

  // Buffers pour la communication des bords
  double *sbufnorth = (double*)calloc(1, bx * sizeof(double));
  double *sbufsouth = (double*)calloc(1, bx * sizeof(double));
  double *sbufeast = (double*)calloc(1, by * sizeof(double));
  double *sbufwest = (double*)calloc(1, by * sizeof(double));
  double *rbufnorth = (double*)calloc(1, bx * sizeof(double));
  double *rbufsouth = (double*)calloc(1, bx * sizeof(double));
  double *rbufeast = (double*)calloc(1, by * sizeof(double));
  double *rbufwest = (double*)calloc(1, by * sizeof(double));
  // Si r == 0, on distribue la grille initiale à tous les processus
  double *grille = NULL;
  if (r == 0) {
      grille = (double*)calloc(n * n, sizeof(double));
      for (int i = 0; i < n; i++) {
          for (int j = 0; j < n; j++) {
              grille[i * n + j] = 2; // Initialisation de la grille
          }
      }

      MPI_Bcast(grille, n * n, MPI_DOUBLE, 0, comm);
  } else {
      // Tous les autres processus reçoivent la grille
      grille = (double*)calloc(n * n, sizeof(double));
      MPI_Bcast(grille, n * n, MPI_DOUBLE, 0, comm);
  }

  // Copie de la grille dans 'aold' pour commencer le calcul
  for (int i = 0; i < bx; ++i) {
    for (int j = 0; j < by; ++j) {
        aold[ind(i+1, j+1)] = grille[(offx + i) * n + (offy + j)];
    }
  }

  // Boucle principale des itérations
  for (int iter = 0; iter < niters; ++iter) {
    // Communication des bords (halo exchange)
      MPI_Status status;
      if(r==0){
        for (int j = 1; j < by + 1; ++j) {
         for (int i = 1; i < bx + 1; ++i) {
            aold[ind(i, j)] = aold[ind(i-1, j)] + aold[ind(i+1, j)] + aold[ind(i, j-1)] + aold[ind(i, j+1)] + aold[ind(i, j)];
            printf("%f\n", aold[ind(i, j)]);
        }
       }

	    for (int i = 0; i < bx; ++i) sbufnorth[i] = aold[ind(i+1, 1)];
	    for (int i = 0; i < bx; ++i) sbufsouth[i] = aold[ind(i+1, by)];
	    for (int i = 0; i < by; ++i) sbufeast[i] = aold[ind(bx, i+1)];
	    for (int i = 0; i < by; ++i) sbufwest[i] = aold[ind(1, i+1)];  
            MPI_Send(sbufnorth, bx, MPI_DOUBLE, north, 9, comm);
            MPI_Send(sbufsouth, bx, MPI_DOUBLE, south, 9, comm);
            MPI_Send(sbufeast, by, MPI_DOUBLE, east, 9, comm);
            MPI_Send(sbufwest, by, MPI_DOUBLE, west, 9, comm);
      }else{
         MPI_Recv(rbufnorth, bx, MPI_DOUBLE, north, 0, comm, &status);
         MPI_Recv(rbufsouth, bx, MPI_DOUBLE, south, 0, comm, &status);
         MPI_Recv(rbufwest, by, MPI_DOUBLE, west,  0, comm, &status);
         MPI_Recv(rbufeast, by, MPI_DOUBLE, east,  0, comm, &status);
         for (int i = 1; i <= bx; ++i) {
            aold[ind(i, 0)] = rbufnorth[i-1];
            aold[ind(i, by+1)] = rbufsouth[i-1];
        }
        for (int j = 1; j <= by; ++j) {
            aold[ind(0, j)] = rbufwest[j-1];
            aold[ind(bx+1, j)] = rbufeast[j-1];
        }
         for (int j = 1; j < by + 1; ++j) {
          for (int i = 1; i < bx + 1; ++i) {
            aold[ind(i, j)] = aold[ind(i-1, j)] + aold[ind(i+1, j)] + aold[ind(i, j-1)] + aold[ind(i, j+1)] + aold[ind(i, j)];
            printf("%f ",aold[ind(i, j)]);
        }
       }
       printf("suivant\n");
	    for (int i = 0; i < bx; ++i) sbufnorth[i] = aold[ind(i+1, 1)];
	    for (int i = 0; i < bx; ++i) sbufsouth[i] = aold[ind(i+1, by)];
	    for (int i = 0; i < by; ++i) sbufeast[i] = aold[ind(bx, i+1)];
	    for (int i = 0; i < by; ++i) sbufwest[i] = aold[ind(1, i+1)];
            MPI_Send(sbufnorth, bx, MPI_DOUBLE, north, 9, comm);
            MPI_Send(sbufsouth, bx, MPI_DOUBLE, south, 9, comm);
            MPI_Send(sbufeast, by, MPI_DOUBLE, east, 9, comm);
            MPI_Send(sbufwest, by, MPI_DOUBLE, west, 9, comm);


    }
   }

  // Libération de la mémoire et finalisation
  free(grille);
  free(aold);
  free(anew);
  free(sbufnorth);
  free(sbufsouth);
  free(sbufeast);
  free(sbufwest);
  free(rbufnorth);
  free(rbufsouth);
  free(rbufeast);
  free(rbufwest);

  MPI_Finalize();
}

