# Real-photo case study (2026-12-06)

One scene (building at a road junction, rain), 16 photos taken on 2026-12-05/06: view {front, side} x lens {1x, 0.5x} x light {day, night} x camera tilt {none, rolled right}. 120 pairs.
Photos stay in `data/real_photos/` (not in git). Canonical names used by the scripts: `{front|side}_{1x|0.5x}_{day|night}_{a|tilt}.jpg` (`a` = upright, `tilt` = rolled right).
Original -> canonical (two files were relabelled after looking at the pictures; please confirm):
- 건물-정면-0.5x-righttlit-light.JPEG  -> front_0.5x_night_tilt   (the picture is a night shot: original name says light)
- 건물-정면-1x-righttlit-light.JPEG    -> front_0.5x_day_tilt     (wide view, building small: original name says 1x)
- all other files: dark -> night, light -> day, righttilt -> tilt, as named.

Pipeline: `real_photos.py XFEAT_REPO EDGES.npz SCENES_DIR OUT` (XFeat top_k 1000, max side 640; float cosine MNN vs 8-level thermometer MNN with the fixed COCO quantile edges; MAGSAC F 1 px and H 3 px inliers), then `real_figs.py` and the grouping in `real_conditions.csv`.
No ground truth: inlier counts are the quantity. F inliers have a chance floor of about 28 at 1 px with ~250 matches (4-factor pairs), so H inliers are the stricter indicator; H assumes a planar facade.
Timings in real_pairs.csv are numpy matching on a cloud CPU and are not used (speed: Table III).

## Second scene: street corner (2026-12-10)

24 photos: view {front, left, right} x lens {1x, 0.5x} x light {day, night} x tilt {none, rolled right} (`도로_{정면,왼측면,우측면}_{0.5,1}_{,우회전_}{다크,라이트}.JPEG` -> `{front|left|right}_{1x|0.5x}_{day|night}_{a|tilt}.jpg`); 276 pairs. Labels checked against the pictures: all consistent (dark = night, light = day, 우회전 = camera rolled right, 0.5 = ultra-wide).
Caveats seen in the pictures: the right view faces a different building, so its 128 pairs with front/left have no scene in common (chance-level control: F about 25, H about 8 inliers for both matchers); four night photos of the left view were taken through a window (reflections).
Pipeline: `real_photos.py` on a folder holding both scene sub-folders (writes `real_pairs.csv`, 396 rows), then `real_two_scenes.py real_pairs.csv OUT` (attributes, bootstrap, `fig_real_scatter.png`). `real_conditions_road.csv` is the street-corner condition table (before the control split).
Result (268 pairs with a scene in common): thermometer keeps 90% of float F inliers (95% CI 89-91), 84% of H inliers (82-85); 130 vs 154 pairs reach 15 H inliers. Building 92/83, street corner same view 88/84.
