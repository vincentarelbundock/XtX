/* One bucket per possible distinct key, bounded by the observation count.
   New representatives link to the previous one in the same bucket.
   A negative entry identifies a duplicate by its one-based representative. */
static xtx_len chained(const rg_keys *K,xtx_len n,double limit,int *mp)
{
    if(!n) return 0;
    int cap = limit < 1 ? 1 : limit < n ? (int)limit : (int)n;
    int *head = tracked_calloc((size_t)cap,sizeof(int));
    int *next = mp ? mp : tracked_calloc((size_t)n,sizeof(int));
    if(!head || !next) xtx_error("cannot allocate groups");
    int U=0;
    for(int i=0;i<n;i++){
        size_t s = ((uint64_t)(uint32_t)rg_hash(K,i) * cap) >> 32;
        int r = head[s];
        while(r && !rg_same(K,r-1,i)) r=next[r-1];
        if(r) next[i]=-r;
        else {
            if (++U > limit) { U=-1;break; }
            next[i]=head[s];
            head[s]=i+1;
        }
    }
    free(head);
    if(!mp) free(next);
    else if(U>0){
        int g=0;
        for(int i=0;i<n;i++)mp[i] = mp[i]<0 ? mp[-mp[i]-1] : ++g;
    }
    return U;
}
static xtx_len fixed(const rg_keys *K,xtx_len n,double limit,int *mp)
{
    if (!n) return 0;
    if (limit<1) return -1;
    size_t size = 2 * (size_t)(limit < n ? limit : n);
    int *slot = tracked_calloc(size,sizeof(int));
    if(!slot) xtx_error("cannot allocate the table of row groups");
    int U=0;
    for (int i=0;i<n;i++) {
        size_t s = ((uint64_t)(uint32_t)rg_hash(K,i) * size) >> 32;
        while(slot[s] && !rg_same(K,slot[s]-1,i))
            if(++s==size) s=0;
        if(slot[s]) {
            if(mp) mp[i]=mp[slot[s]-1];
        } else {
            if (++U > limit) {U=-1; break;}
            slot[s]=i+1;
            if(mp) mp[i]=U;
        }
    }
    free(slot);
    return U;
}
