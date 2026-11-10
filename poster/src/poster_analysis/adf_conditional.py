"""Small notebook-callable linear association and conditional Ridge helpers."""
import numpy as np


def partial_association(x, y, controls=None):
    """Residual correlation/slope, including intercept, with explicit support.

    controls excludes the intercept. No p value is inferred from small groups.
    correlation_df is n - nuisance_rank - 1; undefined quantities remain NaN.
    """
    x,y=np.asarray(x,float).reshape(-1),np.asarray(y,float).reshape(-1)
    z=np.empty((len(x),0)) if controls is None else np.asarray(controls,float)
    if z.ndim==1:
        z=z[:,None]
    if x.shape!=y.shape or z.ndim!=2 or len(z)!=len(x):
        raise ValueError('Aligned vectors and control matrix required')
    if not all(np.isfinite(v).all() for v in [x,y,z]):
        raise ValueError('Finite observations required')
    design=np.c_[np.ones(len(x)),z]
    coef,_,rank,_=np.linalg.lstsq(design,np.c_[x,y],rcond=None)
    residual=np.c_[x,y]-design@coef
    xx,yy=np.sum(residual**2,axis=0)
    df=len(x)-rank-1
    valid=df>=1 and xx>1e-12*max(1,np.sum((x-x.mean())**2)) and yy>1e-12*max(1,np.sum((y-y.mean())**2))
    cross=float(residual[:,0]@residual[:,1])
    return dict(n=len(x),nuisance_rank=int(rank),correlation_df=int(df),valid=bool(valid),
        r=float(np.clip(cross/np.sqrt(xx*yy),-1,1)) if valid else np.nan,
        slope=float(cross/xx) if valid else np.nan,
        residual_x=residual[:,0],residual_y=residual[:,1])


def conditional_ridge_path(x, y, z, test_x, test_z, train_genus, test_genus, lambdas):
    """Ridge on x with unpenalized genus intercepts and nuisance predictors z.

    Matrices: x [train,p], y [train,q], z [train,k]; test matrices retain the
    matching column dimensions. All scales and projections are training-only.
    Returns original-unit coefficients and per-test-row intercepts along the
    penalty path. No test target is accepted. z can have zero columns.
    """
    x,y,z,tx,tz=[np.asarray(v,float) for v in [x,y,z,test_x,test_z]]
    g,tg=np.asarray(train_genus),np.asarray(test_genus)
    lam=np.asarray(lambdas,float)
    if (any(a.ndim!=2 for a in [x,y,z,tx,tz]) or len(x)<2 or x.shape[1]<1
        or len(y)!=len(x) or len(z)!=len(x) or len(g)!=len(x)
        or len(tz)!=len(tx) or len(tg)!=len(tx) or tx.shape[1]!=x.shape[1]
        or tz.shape[1]!=z.shape[1] or lam.ndim!=1 or np.any(lam<=0)
        or np.isnan(lam).any() or not all(np.isfinite(a).all() for a in [x,y,z,tx,tz])):
        raise ValueError('Aligned finite matrices and positive penalties required')
    levels=np.unique(g)
    if not set(tg).issubset(levels):
        raise ValueError('Every test genus needs training calibration')
    means={label:[a[g==label].mean(axis=0) for a in [x,y,z]] for label in levels}
    within=[a-np.stack([means[label][j] for label in g]) for j,a in enumerate([x,y,z])]
    wx,wy,wz=within
    bx,by,bz=[np.stack([means[label][j] for label in tg]) for j in range(3)]
    scales=x.std(axis=0,ddof=0)
    scales=np.where(scales<=1e-8,1.,scales)
    if z.shape[1]:
        projection,_,rank,_=np.linalg.lstsq(wz,np.c_[wx,wy],rcond=None)
        px,py=projection[:,:x.shape[1]],projection[:,x.shape[1]:]
    else:
        px,py=np.empty((0,x.shape[1])),np.empty((0,y.shape[1]))
        rank=0
    rx=(wx-wz@px)/scales
    ry=wy-wz@py
    eigen,vectors=np.linalg.eigh(rx.T@rx/len(x))
    inverse=1/(np.maximum(eigen,0)[None,:]+lam[:,None])
    rhs=vectors.T@(rx.T@ry/len(x))
    beta=np.einsum('pk,lk,kj->lpj',vectors,inverse,rhs)/scales[None,:,None]
    gamma=py[None]-np.einsum('kp,lpq->lkq',px,beta)
    intercept=by[None]-np.einsum('tp,lpq->ltq',bx,beta)-np.einsum('tk,lkq->ltq',bz,gamma)
    baseline=by+(tz-bz)@py
    prediction=intercept+np.einsum('tp,lpq->ltq',tx,beta)+np.einsum('tk,lkq->ltq',tz,gamma)
    return dict(prediction=prediction,baseline=baseline,genus_baseline=by,
        coefficient=beta,nuisance_coefficient=gamma,intercept=intercept,
        feature_scale=scales,nuisance_rank=int(rank),nuisance_x_projection=px,
        nuisance_y_projection=py,center_x=bx,center_y=by,center_z=bz)
