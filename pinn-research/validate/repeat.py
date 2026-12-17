from model import *
if __name__=='__main__':
    with ProcessPoolExecutor(6) as pool:list(pool.map(fit,[(0,s,k) for s in range(101,111) for k in [0,1]]))
