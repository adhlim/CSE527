# Exact multi-index hashing (MIH) for mutual NN, 8-bin codes (2026-12-03, VM, 1 thread, real DISTINCT XFeat descriptors)
NN L1 distance (of max 448): p5/25/50/75/95 = 30/39/47/59/76 ; 2nd NN 36/46/56/67/81 ; random pair 134/155/169/183/202.
Exact: 0 row-argmin mismatches and identical mutual sets vs brute force at K=10,100,945.
| images | DB desc | float brute | byte L1 brute | MIH exact | candidates/query | probes/query |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 10k | 85 ms | 17.5 ms | 13.9 s | 262 (2.6%) | 367k |
| 100 | 100k | 1.22 s | 0.18 s | 19.7 s | 2417 (2.4%) | 346k |
| 945 | 945k | 13.4 s | 3.26 s | 19.1 s | 19876 (2.1%) | 286k |
Conclusion: probing 8 tables x lattice ball of L1 radius ~5-9 costs ~300k cell lookups/query regardless of DB size (~19 s per 1000 queries);
candidates stay ~2% of DB. Break-even vs float ~1.3M descriptors, vs byte L1 brute force >5M; extrapolated to 10M no gain over byte L1 brute force.
Exact MIH is NOT a path to 100x for 64-dim XFeat codes (NN distance is too large relative to random distance).
