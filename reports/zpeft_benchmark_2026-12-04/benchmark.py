"""Synthetic-only reproduction of pinned Z-PEFT CV selection; no input files."""
import hashlib,json,os,platform,resource,time,warnings
import numpy as np, scipy, sklearn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_info, threadpool_limits

def digest(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
rng=np.random.default_rng(1701)
groups=np.repeat(np.arange(22), [9]*6+[8]*16)
blocks=np.empty(182,dtype=int); y=np.empty(182,dtype=int); recipe=np.zeros(182,dtype=int)
for g in range(22):
    idx=np.flatnonzero(groups==g)
    for j,ix in enumerate(np.array_split(idx,2) if g<4 else [idx]):
        blocks[ix]=2*g+j; recipe[ix]=j if g<4 else g%2
        y[ix]=1; y[ix[:max(1,len(ix)//4)]]=0; y[ix]=rng.permutation(y[ix])
X=rng.normal(0,1,(182,49152)); X[:,:64]+=1.2*y[:,None]; X[:,64:128]+=0.7*recipe[:,None]
folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=0).split(np.zeros(len(y)),y,groups))
assert len(folds)==5 and sorted(np.concatenate([te for tr,te in folds]).tolist())==list(range(182))
for tr,te in folds:
    assert not set(groups[tr])&set(groups[te]); assert set(y[tr])==set(y[te])=={0,1}
for b in np.unique(blocks):
    ix=blocks==b; assert len(set(groups[ix]))==1 and set(y[ix])=={0,1}
grid=[(c,cw) for cw in (None,'balanced') for c in (.001,.01,.1,1.,10.,100.)]
config={'grid':grid,'scaler':'StandardScaler defaults within training fold','solver':'lbfgs','penalty':'l2','max_iter':5000,'random_state':0,'tol':1e-4,'positive_class':1,'statistic':'max unweighted mean of 5 fold AUROCs','tie_break':'smaller C then str(class_weight)','permutation_seed':20261203,'proposed_B':199,'threads':1}
fold_record=[{'train':tr.tolist(),'test':te.tolist()} for tr,te in folds]
print(json.dumps({'config':config,'config_sha256':digest(config),'synthetic_folds_sha256':digest(fold_record),'shape':X.shape,'groups':len(set(groups)),'mixed_blocks':len(set(blocks)),'fold_test_sizes':[len(te) for tr,te in folds],'class_counts':np.bincount(y).tolist(),'matrix_mib':X.nbytes/2**20,'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'machine':platform.machine(),'affinity':len(os.sched_getaffinity(0)),'cpu_max':open('/sys/fs/cgroup/cpu.max').read().strip() if os.path.exists('/sys/fs/cgroup/cpu.max') else None,'memory_max':open('/sys/fs/cgroup/memory.max').read().strip() if os.path.exists('/sys/fs/cgroup/memory.max') else None}),flush=True)
prng=np.random.default_rng(20261203); records=[]
with threadpool_limits(limits=1):
    print(json.dumps({'threadpools':threadpool_info()}),flush=True)
    for r in range(2):
        yp=y.copy()
        if r:
            for b in np.unique(blocks):
                ix=np.flatnonzero(blocks==b); yp[ix]=prng.permutation(y[ix]); assert np.array_equal(np.bincount(yp[ix]),np.bincount(y[ix]))
        candidates=[]; iterations=[]; start=time.perf_counter()
        for c,cw in grid:
            aucs=[]
            for tr,te in folds:
                assert set(yp[tr])==set(yp[te])=={0,1}
                with warnings.catch_warnings():
                    warnings.simplefilter('error',ConvergenceWarning)
                    model=make_pipeline(StandardScaler(),LogisticRegression(C=c,class_weight=cw,solver='lbfgs',max_iter=5000,random_state=0)).fit(X[tr],yp[tr])
                assert model[-1].classes_.tolist()==[0,1]
                aucs.append(float(roc_auc_score(yp[te],model.decision_function(X[te])))); iterations.append(int(model[-1].n_iter_[0]))
            candidates.append({'C':c,'class_weight':cw,'mean_auc':float(np.mean(aucs))})
        best=sorted(candidates,key=lambda v:(-v['mean_auc'],v['C'],str(v['class_weight'])))[0]
        rec={'replicate':r,'kind':'synthetic observed' if r==0 else 'synthetic permutation','fits':60,'seconds':time.perf_counter()-start,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'max_optimizer_iterations':max(iterations),'selected':best}; records.append(rec); print(json.dumps(rec),flush=True)
print(json.dumps({'total_fits':sum(r['fits'] for r in records),'total_seconds':sum(r['seconds'] for r in records),'projected_hours_200_mean':np.mean([r['seconds'] for r in records])*200/3600,'projected_hours_200_max':max(r['seconds'] for r in records)*200/3600,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}),flush=True)
