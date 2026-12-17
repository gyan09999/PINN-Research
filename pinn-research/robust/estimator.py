"""Fitted median bands for a grid of 800 points at time 0.2."""
import numpy as np
def features(y):
    center=np.median(y,axis=1)
    dev=1.4826*np.median(np.abs(y-center[:,None,:]),axis=1)
    pad=np.pad(center,((0,0),(16,16)),mode='edge')
    return center,dev,abs(pad[:,32:]-pad[:,:-32])
def apply(y,state):
    center,d,v=features(y)
    ix=3*np.digitize(v,state['ve'],right=True)+np.digitize(d,state['de'],right=True)
    radius=state['q']*state['scales'][ix]
    return center,center-radius,center+radius
def fit(ydev,dev_truth,ycal,cal_truth,cells):
    c,d,v=features(ydev)
    state=dict(ve=np.quantile(v,[.5,.75,.875,.9375,.96875,.984375]),de=np.quantile(d,[1/3,2/3]),q=1.)
    err=abs(dev_truth-c)
    a=np.digitize(v,state['ve'],right=True)
    b=np.digitize(d,state['de'],right=True)
    scales=[]
    for i in range(7):
        for k in range(3):
            mask=(a==i)&(b==k)
            if mask.sum()<80:mask=a==i
            scales.append(max(1e-6,np.percentile(err[mask] if mask.any() else err,95)))
    state['scales']=np.array(scales)
    pred,_,upper=apply(ycal,state)
    z=np.arange(len(cells)),cells
    ratios=np.abs(pred[z]-cal_truth[z])/(upper[z]-pred[z])
    assert len(ratios)==300
    state['q']=np.partition(ratios,285)[285]
    return state
