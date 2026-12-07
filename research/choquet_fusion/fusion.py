"""Monotone, at-most-2-additive Choquet evidence fusion.
Use nonnegative coefficients of singleton, minimum and maximum basis functions.
An ordinary additive score is a nested special case.
"""
import numpy as np
from itertools import combinations
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import StandardScaler

NAMES=['confidence','left','right','near_left','near_right','coherence','bridge','absence_of_conflict']
def evidence(X,independent=False):
    a=np.column_stack([X[:,0],X[:,5],X[:,6],np.maximum(X[:,9],X[:,10]),np.maximum(X[:,11],X[:,12]),X[:,13],X[:,15],1-X[:,14]])
    a=np.clip(a,0.,1.)
    return a[:,:5] if independent else a

def basis(a,kind):
    pairs=list(combinations(range(a.shape[1]),2))
    if kind=='add':return a
    lo=np.column_stack([np.minimum(a[:,i],a[:,j]) for i,j in pairs])
    if kind=='free_pair':return np.column_stack([a,lo])
    hi=np.column_stack([np.maximum(a[:,i],a[:,j]) for i,j in pairs])
    return np.column_stack([a,lo,hi])

def mobius(coef,n,kind):
    c=np.asarray(coef,float)
    if np.any(c< -1e-10):raise ValueError('negative monotone basis coefficient')
    s=c.sum()
    if s<=1e-12:return np.zeros(n),np.zeros((n,n)),0.
    c=c/s;m=c[:n].copy();inter=np.zeros((n,n));pairs=list(combinations(range(n),2));p=len(pairs)
    if kind!='add':
        for k,(i,j) in enumerate(pairs):
            low=c[n+k];high=c[n+p+k];m[i]+=high;m[j]+=high;inter[i,j]=inter[j,i]=low-high
    assert np.isclose(m.sum()+np.triu(inter,1).sum(),1)
    assert np.all(m+np.minimum(inter,0).sum(axis=1)>=-1e-9)
    return m,inter,float(s)

class Fusion:
    def __init__(self,kind='choquet',independent=False,reg=.001):
        self.kind=kind;self.independent=independent;self.reg=reg
    def design(self,X,fit=False):
        a=evidence(X,self.independent);B=basis(a,self.kind);Z=X[:,1:5]
        if fit:self.scaler=StandardScaler().fit(Z)
        Z=self.scaler.transform(Z)
        return np.column_stack([B,Z,np.ones(len(X))]),B.shape[1],a.shape[1]
    def fit(self,X,y):
        A,k,n=self.design(X,True)
        y=np.asarray(y,dtype=float);assert 0<y.sum()<len(y)
        reg=np.full(A.shape[1],self.reg);reg[-1]=0
        def fun(w):
            z=A@w
            loss=np.mean(np.logaddexp(0,z)-y*z)+.5*np.dot(reg,w*w)
            grad=A.T@(expit(z)-y)/len(y)+reg*w
            return loss,grad
        init=np.zeros(A.shape[1]);p=y.mean();init[-1]=np.log(p/(1-p))
        bounds=[(0,None)]*k+[(None,None)]*5 if self.kind!='free_pair' else [(None,None)]*A.shape[1]
        r=minimize(fun,init,jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':1500,'ftol':1e-12,'gtol':1e-7})
        if not r.success:raise RuntimeError(str(r.message))
        self.w=r.x;self.k=k;self.n=n;self.diagnostics={'loss':float(r.fun),'iterations':int(r.nit)}
        return self
    def predict(self,X):
        if not len(X):return np.empty(0)
        A,_,_=self.design(X)
        return expit(A@self.w)
    def audit(self):
        if self.kind=='free_pair':return self.diagnostics
        m,I,scale=mobius(self.w[:self.k],self.n,self.kind)
        names=NAMES[:self.n];shap=m+.5*I.sum(axis=1)
        return dict(**self.diagnostics,scale=scale,singletons=dict(zip(names,m.tolist())),shapley=dict(zip(names,shap.tolist())),interactions={names[i]+' x '+names[j]:float(I[i,j]) for i,j in combinations(range(self.n),2)},minimum_marginal=float(np.min(m+np.minimum(I,0).sum(axis=1))))
