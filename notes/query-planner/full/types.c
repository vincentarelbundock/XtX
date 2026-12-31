/* Standalone experiment. Unsigned b-bit inputs in double columns,
   one bit plane per power of two. Sized only for the accompanying probe. */
#include <stdint.h>
#include <stddef.h>

int pack(const double *x, int n, int p, int bits, uint64_t *planes)
{
    int words = (n + 63) / 64, ok = 1;
#pragma omp parallel for schedule(static) reduction(&:ok)
    for (int j = 0; j < p; j++) {
        for (int w = 0; w < words; w++) {
            uint64_t mask[4] = {0};
            for (int k = 0; k < 64 && w * 64 + k < n; k++) {
                double a = x[(size_t) j * n + w * 64 + k];
                if (!(a >= 0 && a < (1 << bits)) || (int) a != a) {
                    ok = 0;
                    continue;
                }
                for (int b = 0; b < bits; b++)
                    mask[b] |= (uint64_t) (((int) a >> b) & 1) << k;
            }
            for (int b = 0; b < bits; b++)
                planes[(j * bits + b) * words + w] = mask[b];
        }
    }
    return ok;
}

void gram(const uint64_t *planes, int n, int p, int bits, double *out)
{
    int words = (n + 63) / 64;
#pragma omp parallel for schedule(static, 1)
    for (int j = 0; j < p; j++) {
        for (int i = 0; i <= j; i++) {
            uint64_t sum = 0;
            for (int a = 0; a < bits; a++) {
                for (int b = 0; b < bits; b++) {
                    const uint64_t *x = planes + (i * bits + a) * words;
                    const uint64_t *y = planes + (j * bits + b) * words;
                    uint64_t count = 0;
                    for (int w = 0; w < words; w++)
                        count += __builtin_popcountll(x[w] & y[w]);
                    sum += count << (a + b);
                }
            }
            out[i + j * p] = out[j + i * p] = (double) sum;
        }
    }
}
