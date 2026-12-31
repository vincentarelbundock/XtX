"""Benchmark operation recording with operand identities resolved by the host."""
import csv
import random
import sys
from statistics import median
from time import perf_counter_ns
import builder

def flat(rows):
    out = []
    for kind, scan, a, b in rows:
        out.extend([kind, scan, 2, a, b])
    return builder.pack(out)

def native(rows):
    g = builder.empty()
    for kind, scan, a, b in rows:
        builder.binary(g, kind, scan, a, b)
    return g

def nested(rows):
    out = []
    for kind, scan, a, b in rows:
        out.append([kind, scan, 2, a, b])
    return builder.pack([x for row in out for x in row])

def timed(fn):
    begin = perf_counter_ns()
    for _ in range(reps):
        fn(rows)
    return (perf_counter_ns() - begin) / reps / n

rng = random.Random(15)
writer = csv.writer(sys.stdout, lineterminator='\n')
writer.writerow(['nodes', 'nested_ns_node', 'flat_ns_node', 'native_ns_node'])
for n in [1, 4, 16, 64, 256, 1024, 4096]:
    rows = [(1, 0, i-1, -2) for i in range(n)]
    reps = max(10, 65536 // n)
    fns = [nested, flat, native]
    assert len({builder.export_words(fn(rows)) for fn in fns}) == 1
    samples = {fn: [] for fn in fns}
    for _ in range(17):
        for fn in rng.sample(fns, len(fns)):
            samples[fn].append(timed(fn))
    writer.writerow([n, *(round(median(samples[fn]), 2) for fn in fns)])
