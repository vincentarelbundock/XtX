#include <omp.h>
void omp_count(int *n) { *n = omp_get_max_threads(); }
