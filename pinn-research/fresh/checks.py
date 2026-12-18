import csv, numpy as np
from model import *
from reference import reference
from pathlib import Path
for j in range(4):
 m,fn=setup(j)
 for k in (0,1):
  for seed in range(18001,18031):
   w=np.load(f'weights/{j}_{seed}_{k}.npy')
   value,grad=fn(w,k)
   assert np.isfinite(value) and np.isfinite(grad).all()
   if seed==18001:
    d=np.random.default_rng(137).normal(size=w.size);d/=np.linalg.norm(d)
    fd=(fn(w+d*1e-6,k)[0]-fn(w-d*1e-6,k)[0])/2e-6
    assert abs(fd-d@grad)<1e-5
print('All 240 objectives and gradients finite. Eight final directional checks passed.')
a=list(csv.DictReader(open('cases.csv')))
assert len(a)==1600
for path in ['../robust/cases.csv','../validate/cases.csv']:
 if Path(path).exists():
  old={tuple(map(float,r[-2:])) for r in list(csv.reader(open(path)))[1:]}
  assert not old.intersection((float(r['position']),float(r['left'])) for r in a)
  print('No overlap with',path)
for r in csv.DictReader(open('runs.csv')):
 assert np.isclose(float(r['deletion_pct']),100*(float(r['deleted_rmse'])/float(r['full_rmse'])-1))
 assert np.isclose(float(r['random_pct']),np.mean([float(r[f'delete_{i}_pct']) for i in range(5)]))
print('Deletion and random baseline checks passed.')
