/* Linux process RSS, sampled independently of the host interpreter.
   Include samples at both boundaries for short-lived calls. */
#include <stdio.h>
#include <unistd.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <malloc.h>
static pthread_t thread;
static atomic_int stop;
static long initial, peak;
static long rss(void) {
    long pages, resident;
    FILE *f = fopen("/proc/self/statm","r");
    if (!f || fscanf(f,"%ld %ld",&pages,&resident)!=2) abort();
    fclose(f);
    return resident*sysconf(_SC_PAGESIZE);
}
static void sample(void) {
    long now = rss();
    if (now > peak) peak = now;
}
static void *watch(void *unused) {
    while (!atomic_load(&stop)) { sample(); usleep(250); }
    return NULL;
}
void reset_heap(void) { malloc_trim(0); }
void begin_rss(void) {
    malloc_trim(0);
    initial = peak = rss();
    atomic_store(&stop,0);
    if (pthread_create(&thread,NULL,watch,NULL)) abort();
}
void end_rss(double *v) {
    atomic_store(&stop,1);
    pthread_join(thread,NULL);
    sample();
    v[0] = (double)peak/1048576;
    v[1] = (double)(peak-initial)/1048576;
}
