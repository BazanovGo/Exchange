from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
rng = np.random.default_rng(42)
B = 4999
rows = []
tests = ['r1', 'Z', 'r2', 'abs1']


def corr(x, lag):
    a, b = x[:, :-lag], x[:, lag:]
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    return (a*b).sum(1) / np.sqrt((a*a).sum(1)*(b*b).sum(1))


def stats(x):
    return np.column_stack([corr(x, 1), 1 + np.count_nonzero(
        np.diff(x > 0, axis=1), axis=1), corr(x, 2), corr(abs(x), 1)])


def analyze(x, label):
    n = len(x)
    w = int((x > 0).sum())
    k = 2*w*(n-w)
    r, runs, r2, size = stats(x[None, :])[0]
    z = (n*(runs-.5)-k)/np.sqrt(k*(k-n)/(n-1))
    row = dict(id=label, N=n, wins=w, R=int(runs), expected=1+k/n,
               r1=r, Z=z, r2=r2, abs1=size)
    for sign, mask in [('win', x[:-1]>0), ('loss', x[:-1]<0)]:
        row['Pwin_after_'+sign] = (x[1:][mask]>0).mean()
    target = np.array([r, runs, r2, size])
    center = np.array([0, 1+k/n, 0, 0])
    count = np.zeros(4)
    for i in range(0, B, 64):
        sample = rng.permuted(np.broadcast_to(x, (min(64, B-i), n)), axis=1)
        count += (abs(stats(sample)-center) >= abs(target-center)-1e-12).sum(0)
    row.update(zip(['p_'+t for t in tests], (count+1)/(B+1)))
    rows.append(row)


for f in sorted((root/'csv').rglob('*.csv*')):
    df = pd.read_csv(f)
    for period, d in df.groupby('период'):
        d = d[d['примечание'].isna()]
        assert d['выход'].is_monotonic_increasing, f
        s = d['результат, USD']
        assert np.isfinite(s).all()
        label = f.name.split('.')[0]+' '+period
        analyze(s[s != 0].to_numpy(float), label)
        if label.startswith('7F'):
            daily = s.groupby(d['выход']).sum()
            if len(daily) < len(s):
                analyze(daily[daily != 0].to_numpy(float), label+' daily')

out = pd.DataFrame(rows)
for period in ['IS', 'OOS']:
    mask = out.id.str.split().str[1] == period
    p = out.loc[mask, ['p_'+t for t in tests]].to_numpy().ravel()
    order = p.argsort()
    q = np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]
    out.loc[mask, ['q_'+t for t in tests]] = q[order.argsort()].clip(max=1).reshape(-1,4)

# Sensitivity to flat trades (descriptive, original spacing)
full = {}
for f in sorted((root/'csv').rglob('*.csv*')):
    for period, d in pd.read_csv(f).groupby('период'):
        d = d[d['примечание'].isna()]
        s = d['результат, USD']
        label = f.name.split('.')[0]+' '+period
        for suffix, v in [('', s), (' daily', s.groupby(d['выход']).sum())]:
            a = v.to_numpy(float)[None, :]
            full[label+suffix] = [len(v), corr(a,1)[0], corr(abs(a),1)[0]]
out[['N_all','r1_all','abs1_all']] = [full[key] for key in out.id]
out.to_csv(root/'vince.csv', index=False, float_format='%.9g')
