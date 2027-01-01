/* Read jemalloc counters from the calling thread. Only the separate
   memory workers load this adapter. One bracket at a time per process. */
#include <stddef.h>
#include <stdint.h>

extern int mallctl(const char *, void *, size_t *, void *, size_t);
static uint64_t before;
static int status;

void heap_begin(void)
{
    size_t size = sizeof(before);
    status = mallctl("thread.allocated", &before, &size, NULL, 0);
    status |= mallctl("thread.peak.reset", NULL, NULL, NULL, 0);
}

void heap_end(double *bytes)
{
    uint64_t peak = 0, after = 0;
    size_t size = sizeof(peak);
    status |= mallctl("thread.peak.read", &peak, &size, NULL, 0);
    status |= mallctl("thread.allocated", &after, &size, NULL, 0);
    bytes[0] = status ? -1 : (double)peak;
    bytes[1] = status ? -1 : (double)(after - before);
}
