#!/usr/bin/env bash
set -eu
unset OMP_NUM_THREADS
export OMP_WAIT_POLICY=PASSIVE
echo 'host,mask,cpus,physical,default,max,policy,request,sessions,blas_requested,latency_ms,cpu_ms,peak_MiB,fork_workers' > default_r.csv
for mask in 0-3 0,1,8,9 0,1; do
  physical=2
  if [ "$mask" = 0-3 ]; then physical=4; fi
  for pair in '1 1' '2 1' '1 2'; do
    read -r count blas <<< "$pair"
    if [ "$mask" = 0,1 ] && [ "$pair" != '1 1' ]; then continue; fi
    export OPENBLAS_DEFAULT_NUM_THREADS=$blas OPENBLAS_NUM_THREADS=$blas
    d=$(mktemp -d)
    pids=()
    for i in $(seq "$count"); do
      taskset -c "$mask" Rscript default.R "${mask//,/:}" "$physical" "$count" "$i" "$d" > "$d/$i.csv" &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
    cat "$d"/*.csv >> default_r.csv
  done
done
