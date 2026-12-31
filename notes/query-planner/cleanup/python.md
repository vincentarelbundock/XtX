# Python planner cleanup, a79j

## Remove two duplicate scans

[Patch](python/remove.patch) for the private paired prediction path. The only initial caller, _plan.predict, checks the converted b and V before calling _predict. Its only recursive call changes the design while passing both operands unchanged. Remove the second pair of short-circuit tests in the structured branch. Net −1 source line, −2 predicates and no lost numerical route. The public NumPy prediction diagonal uses a different streaming path.

[Paired timings](python/timing.csv) use a one-hot design, asymmetric V and an independent b. Every run asserts the predict plan and checks both results against indexing. With one worker, 32,768 × 256 went from 466 to 416 µs, with four requested workers from 451 to 439 µs. At 128 × 8 both versions took about 29 µs. Planning including capture stayed near 11 µs. Traced peak allocations differed by at most 65 bytes. The isolated candidate passed 397 graph, fusion, quadratic and tiled tests with one skip. [80 more cases](python/check.py) yielded identical values, shapes, warnings and errors, with no output overlap. These include scaled and unscaled mixed interactions, coefficient vectors and columns, nonfinite values and extreme magnitudes.

## Retain layout restrictions pending a stronger numerical contract

[Rejected experiment](python/layout.patch) removes two Fortran-order gates. The core now accepts both contiguous layouts. [Measurements](python/layout.csv) use a C-order private dense Design and direct array helper. Public from_array currently converts to Fortran order. For 32,768 × 8 and one worker, the private array helper went from 1,671 to 324 µs and 4,096 to 256 KiB traced peak. The paired design went from 516 to 484 µs. All 262 targeted tests passed. But with NumPy underflow set to raise, a C-order 2 × 3 array filled with 1e-200 and V = I previously raised FloatingPointError and now returns zeros silently. Keep the original dispatch. If revisited, isolate the paired path and validate strided inputs separately.

## Other decisions

- Keep the tiled wrapper. It is a separately exercised interface accepting instruction lists and rejecting strided or mis-sized operands. The compiler alone cannot guarantee those properties for direct calls.
- Keep the streaming design bounds check. The dense C kernel checks V and finite outputs, which cannot detect a finite underflow in X.
- Keep the structured sparse dispatch per the [prior comparison](../sparse-gate.md). Full-axis and coordinate selections also have distinct storage costs. Expanding all rectangular requests can exhaust scratch.
- The public namespace already excludes convenience diagonals. Internal calls retain explicit factor and scale semantics.

## Reproduce

Run `bash notes/query-planner/cleanup/python/run.sh` from the repository root with the Python extension built in python/build/cp314. Each trial changes an isolated package copy. The script prints its temporary results directory. Alternating process batches report median microseconds, 24 batches of 10 calls for scan removal and 12 of two for layout. Peaks are from tracemalloc, excluding native scratch outside Python's allocator. CPU 3 alone was assigned, so four requested workers exercise scheduling and do not measure parallel scaling. BLAS used one thread.
