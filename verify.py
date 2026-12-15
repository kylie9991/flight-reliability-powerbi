"""Independent check of the DAX measures and matched departure windows."""
from pathlib import Path
import hashlib, urllib.request
import pandas as pd
import numpy as np

url = 'https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/nycflights13/flights.csv'
file = Path('flights.csv')
if not file.exists():
    urllib.request.urlretrieve(url, file)
assert hashlib.sha256(file.read_bytes()).hexdigest() == 'b791a2590c9167aa0bd3cb45af3f64101180878cf088c183eae4011e3a654f42'
f = pd.read_csv(file)
assert f.rownames.is_unique and len(f) == 336776
assert not f[['origin','dest','carrier','month','hour']].isna().any().any()
assert f.hour.between(0,23).all()
f['late'] = (f.arr_delay >= 15).where(f.arr_delay.notna()).astype(float)
f['band'] = pd.cut(f.hour, [-1,5,11,17,23], labels=['00–05','06–11','12–17','18–23'])
assert f.late.sum() == 80100 and f.late.count() == 327346
def summary(key):
    return f.groupby(key,observed=True).agg(scheduled=('rownames','size'),known=('late','count'),
        delayed=('late','sum'),rate=('late','mean'),p90=('arr_delay',lambda s:s.quantile(.9)),
        minutes=('arr_delay',lambda s:s.clip(lower=0).sum()))
# Equal weights for the two time windows within each stratum.
g = f.groupby(['origin','dest','carrier','month','band'],observed=True).late.agg(['count','mean']).unstack()
def compare(minimum):
    common = g[g['count'][['06–11','18–23']].min(axis=1,skipna=False)>=minimum]
    weights = common['count'][['06–11','18–23']].min(axis=1)
    rates = [np.average(common['mean'][b],weights=weights) for b in ('06–11','18–23')]
    return len(common), weights.sum(), *rates, rates[1]-rates[0]
if __name__ == '__main__':
    for dim in ['origin','band','month']:
        print(summary(dim).round(5))
    for k in [5,10,20]:
        print(k, compare(k))
    print('P90',f.arr_delay.quantile(.9),'minutes',f.arr_delay.clip(lower=0).sum())
    print('carriers',f.carrier.nunique(),'destinations',f.dest.nunique())
