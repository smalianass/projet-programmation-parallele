#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

// Fonction pour appliquer le stencil sur une sous-grille
void apply_stencil(double **grid, double **new_grid, int start_row, int end_row, int n) {
    for (int i = start_row; i < end_row; ++i) {
        for (int j = 1; j < n - 1; ++j) {
            new_grid[i][j] = 0.25 * (grid[i - 1][j] + grid[i + 1][j] + grid[i][j - 1] + grid[i][j + 1]);
        }
    }
}

// Fonction pour afficher une grille
void print_grid(double **grid, int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            printf("%f ", grid[i][j]);
        }
        printf("\n");
    }
}

int main(int argc, char *argv[]) {
    int rank, size, n = 5, niters = 3;
    double **grid, **new_grid;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Allocation mémoire pour les grilles
    grid = (double **)malloc(n * sizeof(double *));
    new_grid = (double **)malloc(n * sizeof(double *));
    for (int i = 0; i < n; ++i) {
        grid[i] = (double *)malloc(n * sizeof(double));
        new_grid[i] = (double *)malloc(n * sizeof(double));
    }

    // Initialisation de la grille (uniquement dans le processus 0)
    if (rank == 0) {
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                grid[i][j] = (i + j) * 1.0; // Exemple simple
            }
        }
        printf("Grille initiale (séquentielle) :\n");
        print_grid(grid, n);
    }

    // Distribution des sous-grilles entre les processus
    int rows_per_process = (n - 2) / size;
    int start_row = rank * rows_per_process + 1;
    int end_row = (rank == size - 1) ? (n - 1) : (start_row + rows_per_process);

    // Synchronisation de la grille initiale à tous les processus
    MPI_Bcast(&(grid[0][0]), n * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Application des itérations du stencil
    for (int iter = 0; iter < niters; ++iter) {
        // Appliquer le stencil sur la sous-grille locale
        apply_stencil(grid, new_grid, start_row, end_row, n);

        // Communication des bords entre processus
        if (rank > 0) {
            MPI_Send(&(new_grid[start_row][0]), n, MPI_DOUBLE, rank - 1, 0, MPI_COMM_WORLD);
            MPI_Recv(&(new_grid[start_row - 1][0]), n, MPI_DOUBLE, rank - 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
        if (rank < size - 1) {
            MPI_Send(&(new_grid[end_row - 1][0]), n, MPI_DOUBLE, rank + 1, 0, MPI_COMM_WORLD);
            MPI_Recv(&(new_grid[end_row][0]), n, MPI_DOUBLE, rank + 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }

        // Mise à jour de la grille globale
        for (int i = start_row; i < end_row; ++i) {
            for (int j = 1; j < n - 1; ++j) {
                grid[i][j] = new_grid[i][j];
            }
        }

        // Synchronisation des résultats
        MPI_Gather(&(grid[start_row][0]), rows_per_process * n, MPI_DOUBLE,
                   &(grid[1][0]), rows_per_process * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        // Affichage de la grille après chaque itération (uniquement dans le processus 0)
        if (rank == 0) {
            printf("\nGrille après l'itération %d (MPI) :\n", iter + 1);
            print_grid(grid, n);
        }
    }

    // Libération de la mémoire
    for (int i = 0; i < n; ++i) {
        free(grid[i]);
        free(new_grid[i]);
    }
    free(grid);
    free(new_grid);

    MPI_Finalize();
    return 0;
}

