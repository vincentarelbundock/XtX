# Python C extension experiment

The extension uses the shared factor grouping algorithm before row prediction on a single unscaled factor design. It evaluates one representative per observed combination and expands backwards in place. IDs follow first occurrence, so expansion cannot overwrite a representative still needed. The map is rebuilt because input arrays can change.

The [first version](first-bound.csv) allowed a grid smaller than the row count. With 399,424 distinct patterns among 400,000 rows, one worker went from 26.18 to 32.66 ms and four from 19.82 to 22.58 ms. The final version bounds the two grid arrays together by the row map size. This guarantees at least two rows per possible cell on average. It can miss highly repeated inputs with large, sparsely occupied grids.

[Final wall times](quadratic.csv) are medians of nine calls in ms on a prepared design. All 12 paired result hashes matched. The controls bypass grouping, and differences there indicate timing variability.

| Design | One worker before → after | Four workers before → after |
|---|---:|---:|
| 200 levels | 10.97 → 0.44 | 4.40 → 0.44 |
| 16 × 16 interaction | 15.07 → 1.03 | 10.23 → 1.30 |
| 200 + 16 levels | 10.58 → 1.06 | 7.19 → 1.04 |
| Factor + continuous control | 7.39 → 7.36 | 5.02 → 5.02 |
| Random 632 × 632 control | 29.50 → 27.41 | 18.67 → 20.49 |
| Nearly unique control | 29.93 → 26.96 | 18.82 → 17.98 |

Run [quadratic.py](quadratic.py) with each installed extension, changing the label from old to new for the second build.

```sh
for t in 1 4; do
    OMP_NUM_THREADS=$t OPENBLAS_NUM_THREADS=1 taskset -c 2-5 python quadratic.py old "$t"
done
```
