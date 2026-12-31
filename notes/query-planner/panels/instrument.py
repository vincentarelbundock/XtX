"""Change only sources in a temporary export. Instrument outside timed calls."""
from pathlib import Path
import sys

root = Path(sys.argv[1]) / 'c/src'
pre = '''#include <stdlib.h>
#include <stdio.h>
#include <time.h>
#define TRIAL (getenv("PANEL_TRIAL") != NULL)
#define STATS (getenv("PANEL_LOG") != NULL)
'''
path = root/'tiles.c'
s = path.read_text().replace('if (a.borrow) size -= p*a.rows;', '''if (a.borrow) {
        size -= p*a.rows;
        if (TRIAL) {
            xtx_len live = size / a.rows;
            int b = xtx_block_rows(live, XTX_BLAS_PANEL);
            a.rows = a.n < b ? (int)a.n : b;
            size = live*a.rows;
        }
    }''').replace('    double **G = !a.group', '''    if (STATS) fprintf(stderr, "tiles,%d,%d,%lld,%d\\n",T,a.rows,(long long)size*8,a.borrow);
    double **G = !a.group''')
s=s.replace('    if (borrow) width -= p;', '''    if (borrow) {
        width -= p;
        if (TRIAL) {
            B = xtx_block_rows(width,XTX_BLAS_PANEL);
            if (n < B) B = (int)n;
        }
    }''').replace('    panel_job job =', '''    if (STATS) fprintf(stderr,"panel,%d,%d,%lld,%d\\n",T,B,(long long)at_least_one(width*B)*8,borrow);
    panel_job job =''')
path.write_text(pre+s)
path=root/'structured.c'
s=path.read_text().replace('    const int tile = PRODUCT_TILE;', '    const int tile = TRIAL ? INT_MAX : PRODUCT_TILE;',1)
s=s.replace('    int t;\n    for (int j = 0; j < n;)', '''    int t;
    int stats = STATS;
    for (int j = 0; j < n;)''',1)
s=s.replace('            int blas = T > 1 ? xtx_blas_begin()', '''            struct timespec start,stop;
            if (stats) clock_gettime(CLOCK_MONOTONIC,&start);
            int blas = T > 1 ? xtx_blas_begin()''',1)
s=s.replace('            xtx_check_interrupt();\n            i += mi;', '''            if (stats) {
                clock_gettime(CLOCK_MONOTONIC,&stop);
                int calls=0;
                for (int w=0;w<T;w++) if(p[w].k) calls+=1+(!p[w].b && i==j && nj>mi);
                fprintf(stderr,"tile,%d,%d,%d,%d,%.3f\\n",T,mi,nj,calls,
                        (stop.tv_sec-start.tv_sec)*1e3+(stop.tv_nsec-start.tv_nsec)*1e-6);
            }
            xtx_check_interrupt();
            i += mi;''',1)
path.write_text(pre+s)
