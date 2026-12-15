# 2026-12-03 scale-up speed (diagnostic, preliminary)
One query image (1000 XFeat descriptors) vs database of K images, exact MNN, 8-bin byte L1 vs float C++ AVX2 (same fused loop).
Environment: Linux VM on Core Ultra 7 155H (hybrid P/E cores), 4 vCPU, 3.9 GB RAM, not bare metal. Treat absolute times as indicative;
final numbers should be rerun natively. Real descriptors up to 1543 images; larger K is TILED (tiled=1; speed only).
Not measured: float at K=10000 (2.56 GB > VM RAM guard). K=5000 float is a single run (no repeats). K=5000 byte_L1 = 21046 ms
(2 reps, from the console log of the first run; not in scale_t1.csv).

## CORRECTION (2026-12-03, found while building the MIH test)
The "1544 real images" in the first scale runs contain only 946 DISTINCT descriptor sets: the same source image's d1 is stored once per warp/pair
(e.g. the query's set appears 3 times). Consequences: (1) timings are unaffected (brute force cost does not depend on values);
(2) the `mutual` column of scale_t1.csv, native_t*.csv and results_native* is meaningless (the DB contained exact copies of the query, all 1000 queries "matched");
(3) "tiled" really starts above 945 images, not 1543. Distinct, de-duplicated data: mih/query_unique.f32, mih/pool_unique.f32 (945 pool images).
