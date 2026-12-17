import fitz,zipfile,pathlib,csv
from pathlib import Path
p=fitz.open('PINN_compendium.pdf')
links=[l for page in p for l in page.get_links()]
print('link targets',len(set(q.get('uri') for q in links if q.get('uri'))))
assert all(0<=l['page']<1000 for l in links if l['kind']==1)
for name,n in [('Review_and_methods',60),('Research_abstract',1)]:assert len(fitz.open(name+'.pdf'))==n
for name,count in [('Source_matrix',36),('Deletion_index',140),('Case_index',800),('Contents',1000)]:assert len(list(csv.DictReader(open(name+'.csv'))))==count
with zipfile.ZipFile('Research_materials.zip','w',8) as z:
 z.writestr('atlas/',b'')
 for s in 'Contents.csv Source_matrix.csv Deletion_index.csv Case_index.csv refs.json extra_refs.json comparisons.txt replicate.txt data.py book.py qa.py validate/Coverage.png influence/Front_shift.png influence/counterfactuals.csv robust/Stability.png robust/stability.csv robust/results.csv robust/cases.csv robust/experiment.py robust/model.py robust/reference.py robust/redraws.csv robust/requirements.txt'.split():z.write(s)
 for s in Path('robust/weights').glob('[0-3]_4?_1.npy'):z.write(s,'weights/'+s.name)
with zipfile.ZipFile('Research_materials.zip') as z:print(len(z.namelist()),z.testzip())
