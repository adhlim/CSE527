# FAISS baseline vs 8-bin thermometer codes (2026-12-03) — diagnostic, preliminary
Task: 1000 query descriptors (XFeat, COCO image 000000267946) -> 1-NN in a DB of 945,000 DISTINCT real XFeat descriptors (945 images, de-duplicated). 1 thread.
Environment: cloud container, Intel Xeon 2.30 GHz (2 vCPU, shared) -- NOT the honest native setting; use for relative comparison only. faiss-cpu 1.16.0.
Binary code = 8-bin thermometer, 7 bits/dim -> 448 bits = 56 B (Hamming == L1 on bin indices). Float = 64 x float32 = 256 B.
correct_nn_rate = fraction of the 1000 query keypoints whose returned NN is a geometrically correct match (within 3 px of H-projected location in the 3 warped views of the same image, which are in the DB as distractor-embedded partners).
recall_vs_float_exact = same NN as exact float cosine (penalises binary for picking different-but-valid neighbours; correct_nn_rate is the more relevant column).
Index: HNSW M=32 efC=80; IVF nlist=4096 (trained on 100k vectors; faiss warns it wants >=160k); PQ 8 bit codes.
