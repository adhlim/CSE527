"""Speed-ups over float for the packed4 run (median ms per K and thread count), and the byte8_L1 anchor against Table III.
usage: python summarize_packed4.py results_native"""
import sys, glob, pandas as pd
d = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(f'{sys.argv[1]}/packed4_t*.csv'))])
w = d.pivot_table(index=['threads', 'images'], columns='method', values='median_ms')
for c in ('byte8_L1', 'byte16_L2', 'packed4_L2'): w[f'x_{c}'] = (w['float_fused'] / w[c]).round(2)
print(w.round(1).to_string()); w.to_csv(f'{sys.argv[1]}/summary_packed4.csv')
