"""Python side of the pipeline: XFeat descriptors of one image -> raw float32 file (N x 64, L2-normalised).
usage: python extract_descriptors.py XFEAT_REPO IMAGE OUT.f32 [max_side=640] [top_k=1000]
Same pre-processing as real_photos.py (longest side 640, multiples of 32). Needs torch + opencv."""
import sys, numpy as np, torch, cv2
sys.path.insert(0, sys.argv[1]); from modules.xfeat import XFeat
max_side = int(sys.argv[4]) if len(sys.argv) > 4 else 640; top_k = int(sys.argv[5]) if len(sys.argv) > 5 else 1000
im = cv2.imread(sys.argv[2], cv2.IMREAD_COLOR); h, w = im.shape[:2]; s = min(1, max_side / max(h, w))
im = cv2.resize(im, (max(64, int(w * s) // 32 * 32), max(64, int(h * s) // 32 * 32)), interpolation=cv2.INTER_AREA)
t = torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB).copy()).permute(2, 0, 1)[None].float() / 255.
with torch.inference_mode(): f = XFeat(top_k=top_k).detectAndCompute(t, top_k=top_k)[0]
d = f['descriptors'].cpu().numpy().astype(np.float32); d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
np.ascontiguousarray(d).tofile(sys.argv[3]); print(f'{len(d)} descriptors -> {sys.argv[3]}')
