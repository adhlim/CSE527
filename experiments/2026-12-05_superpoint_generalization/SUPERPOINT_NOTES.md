# SuperPoint generalization (2026-12-05)
Same protocol as XFeat/SIFT: COCO calibration (192 images, 115,657 desc) -> edges; test = 192 COCO warp pairs + 580 HPatches pairs;
exact MNN, correct = within 3 px of H-projected point. SuperPoint v1 (magicleap weights), 256-d, own minimal re-implementation
(NMS r=4, thr 0.005, border 4, top-1000, bilinear sampled descriptors, L2-normalised). Float baseline = cosine.
Caveats: COCO warp photometric gain/bias redrawn (seed 20261114), geometry identical to stored H; "bytes" column = index bytes
(256*log2(L)/8); thermometer storage is 256*(L-1)/8 bytes (8 levels -> 224 B vs 1024 B float).
Strategies: uniform / quantile / lloyd; levels 4/8/16. No PCA arm here.
Headline (quantile, 8 levels, idx_L1 == Hamming on thermometer): COCO 95.3% vs float 95.3%; HPatches 74.1% vs 74.4% (99.4% of float's correct matches).
Code: session notebook only (not yet a script in repo).
