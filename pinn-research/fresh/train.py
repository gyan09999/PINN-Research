from model import fit,ProcessPoolExecutor
import os
if __name__=='__main__':
 os.makedirs('weights',exist_ok=True)
 with ProcessPoolExecutor(5) as p:
    list(p.map(fit,[(j,s,k) for s in range(18001,18031) for j in [3,0] for k in [0,1]]))
