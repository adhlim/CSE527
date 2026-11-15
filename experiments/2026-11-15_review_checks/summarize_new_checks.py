import pandas as pd, glob
d=pd.concat([pd.read_csv(f) for f in sorted(glob.glob('results/new_checks_*.csv.gz'))]); assert d.pair.nunique()==580
g=d.groupby(['check','config'],sort=False).agg(mutual=('mutual','sum'),correct=('correct_3px','sum'),tie_rows=('tie_rows','mean')).reset_index()
g['precision']=(100*g.correct/g.mutual).round(2); g['tie_rows']=(100*g.tie_rows).round(2)
g.to_csv('results/new_checks_summary.csv',index=False); pd.set_option('display.width',200); print(g.to_string(index=False))
