/* Exploratory code only. Preserve the serial order of the partial sums by
   doing the same sum intervals in concurrent waves. */
    if (k > 1 && nt > k) {
        xtx_sums init;
        xtx_sums_init(&init, n, k, 1, &o, &len);
        if (init.every) {
            xtx_len nb = xtx_block_count(n, init.every);
            int R = xtx_reduce_threads(nt/k, nb, n, len);
            if (R > 1) {
                observed[0]=R; observed[1]=k;
                double **buf = xtx_chunk_acc(init.total[0],R,len);
                int team = R*k;
                for (xtx_len block=0;block<nb;block+=R) {
                    int count = R < nb-block ? R : (int)(nb-block);
                    #pragma omp parallel for num_threads(team) schedule(static)
                    for (int t=0;t<team;t++) {
                        int r=t/k, j=t%k;
                        if (r>=count) continue;
                        xtx_len a = (block+r)*init.every;
                        xtx_len b = a+init.every < n ? a+init.every : n;
                        double *dest=buf[r]+(xtx_len)j*G;
                        xtx_zero(dest,G);
                        gsum_rows(codes,n,G,1,w+j*(row_major?1:n),row_major?k:0,a,b,dest);
                    }
                    for(int r=0;r<count;r++)
                        for(xtx_len j=0;j<len;j++) o[j]+=buf[r][j];
                    xtx_check_interrupt();
                }
                return;
            }
        }
    }
