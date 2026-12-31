"""Exploratory external analysis. No fitting, score changes, or image generation."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
import scipy

CLASS_COUNT=12
SOURCES_PER_CLASS=10
BOOTSTRAP=5000
SEED=20261219
KEYS=['source_id','prompt_type','denoise']
DIM=['expert_type','expert_struct','expert_mat','expert_aes']
ROUNDS=[f'RATER_{i}' for i in range(1,5)]
METRICS={'F':'F_feature','S':'S_score','C':'C_class','N':'N_neighborhood','PSNR':'psnr_db','SSIM':'ssim'}
EXT='data/explainability/external_validation'

def read(path, *id_fields):
    return pd.read_csv(path, encoding='utf-8-sig', dtype={field:'string' for field in id_fields})

def load(root, sim):
    manifest=root/EXT/'task_manifest.csv'
    auto=root/EXT/'automatic_scores.csv'
    ratings = root/EXT
    mm=read(manifest,'task_id').query("status == 'SUCCESS'")
    assert len(mm)==mm.task_id.nunique()==720
    core=mm[['task_id',*KEYS,'output_path']].copy()
    a=read(auto,'generation_task_id').rename(columns={'generation_task_id':'task_id','image_id':'automatic_image_id'})
    d=pd.merge(core,a[['task_id',*KEYS,'automatic_image_id','C_class','F_feature','N_neighborhood','S_score','error']],on=['task_id',*KEYS],validate='one_to_one')
    assert len(d)==720 and d.error.astype('string').fillna('').eq('').all() and (d.N_neighborhood==0).sum()==13
    C,F,N=d[['C_class','F_feature','N_neighborhood']].to_numpy().T
    S=.8*np.minimum.reduce([C,F,N])+.2*(.2*C+.5*F+.3*N)
    np.testing.assert_allclose(S,d.S_score,atol=1e-9,rtol=0)
    s=read(sim,'task_id')
    assert len(s)==720
    if 'output_path' in s:
        s['output_path']=s.output_path.map(lambda x: x.replace('\\','/').casefold())
        d['output_path']=d.output_path.map(lambda x: x.replace('\\','/').casefold())
        sim_keys=[*KEYS,'output_path']
    else:
        # Compact export is written only after the manifest/output-path join above.
        sim_keys=[*KEYS,'task_id']
    d=pd.merge(d,s[[*sim_keys,'psnr_db','ssim']],on=sim_keys,validate='one_to_one')
    assert len(d)==720
    rating_paths=[ratings/f'expert_{i}_ratings.csv' for i in range(1,5)]
    for rid,p in zip(ROUNDS,rating_paths):
        r=read(p,'task_id').rename(columns={'version':'prompt_type','image_id':'visual_image_id'})
        assert len(r)==r.task_id.nunique()==720 and set(r.rater)=={rid}
        scores=r[DIM].to_numpy()
        assert np.all((scores>=0)&(scores<=10)&(scores==scores.astype(int)))
        np.testing.assert_allclose(scores.mean(axis=1),r.expert_composite,rtol=0,atol=1e-10)
        d=d.merge(r[['task_id',*KEYS,'visual_image_id',*DIM,'expert_composite']].rename(
            columns={name:rid+'_'+name for name in ['visual_image_id',*DIM,'expert_composite']}),
            on=['task_id',*KEYS],validate='one_to_one')
        assert len(d)==720
    for rid in ROUNDS[1:]:
        assert d[f'{ROUNDS[0]}_visual_image_id'].eq(d[f'{rid}_visual_image_id']).all()
    d['visual_image_id']=d[f'{ROUNDS[0]}_visual_image_id']
    d['category']=d.source_id.str.split('/').str[0]
    d=d.sort_values(['category','source_id','denoise','prompt_type'],ignore_index=True)
    assert set(d.groupby('category').source_id.nunique())=={10}
    assert d.category.nunique()==12
    assert set(d.groupby(['prompt_type','denoise']).size())=={120}
    assert len(d.groupby('source_id'))==120 and set(d.groupby('source_id').size())=={6}
    assert not d.source_id.eq('Chinese_Palace/001.jpg').any() and d.source_id.eq('Chinese_Palace/011.jpg').sum()==6
    values=[*METRICS.values(),*(r+'_expert_composite' for r in ROUNDS)]
    assert np.isfinite(d[values]).all(axis=None)
    table=d[['visual_image_id','automatic_image_id','task_id','category',*KEYS,*METRICS.values(),
             *(r+'_'+dim for r in ROUNDS for dim in [*DIM,'expert_composite'])]]
    return table,values,{p.name:sha256(p.read_bytes()).hexdigest() for p in [manifest,auto,sim,*rating_paths]}

def corr(x,y,axis=1):
    a=x-x.mean(axis=axis,keepdims=True);b=y-y.mean(axis=axis,keepdims=True)
    den=np.sqrt(np.sum(a*a,axis=axis)*np.sum(b*b,axis=axis))
    return np.divide(np.sum(a*b,axis=axis),den,out=np.full_like(den,np.nan),where=den>0)

def membership(x,m, reverse=False):
    z=-x if reverse else x
    lo=rankdata(z,method='min',axis=1)-1
    hi=rankdata(z,method='max',axis=1)
    return np.clip((m-lo)/(hi-lo),0,1)

def auc_from_membership(metric,neg,pos):
    order=np.argsort(metric,axis=1,kind='stable')
    sorted_metric=np.take_along_axis(metric,order,axis=1)
    n=np.take_along_axis(neg,order,axis=1)
    p=np.take_along_axis(pos,order,axis=1)
    cum=np.pad(np.cumsum(n,axis=1),((0,0),(1,0)))
    lo=rankdata(sorted_metric,method='min',axis=1).astype(int)-1
    hi=rankdata(sorted_metric,method='max',axis=1).astype(int)
    anchors=(np.take_along_axis(cum,lo,axis=1)+np.take_along_axis(cum,hi,axis=1))*.5
    denom=n.sum(axis=1)*p.sum(axis=1)-(p*n).sum(axis=1)
    # Quartile memberships may overlap in resamples with ties across both
    # boundaries. Remove self comparisons if that happens.
    num=(anchors*p).sum(axis=1)-.5*(p*n).sum(axis=1)
    return np.divide(num,denom,out=np.full_like(denom,np.nan),where=denom>0)

def stats(cubes, count_metrics, secondary=True):
    n,s,k,v=cubes.shape
    assert k==6
    z=cubes.reshape(n,s*k,v)
    ranks=rankdata(z,axis=1)
    # Within-setting ranks compare sources under the exact same prompt and denoise condition.
    rs=rankdata(cubes,axis=1)-(s+1)/2
    # Within-source ranks compare the six reconstructions of each photographed view.
    rw=rankdata(cubes,axis=2)-(k+1)/2
    out={}
    for i in range(len(ROUNDS)):
        for j in range(i+1,len(ROUNDS)):
            left,right=count_metrics+i,count_metrics+j
            pair=f'{ROUNDS[i]}_vs_{ROUNDS[j]}'
            out[('between_reviews',pair,'pooled_spearman')]=corr(ranks[:,:,left],ranks[:,:,right])
            out[('between_reviews',pair,'within_setting_rank_r')]=corr(
                rs[:,:,:,left].reshape(n,-1),rs[:,:,:,right].reshape(n,-1))
    for j,rid in enumerate(ROUNDS):
        col=count_metrics+j
        raw=z[:,:,col]
        a=membership(raw,s*k/4)
        b=membership(raw,s*k/4,True)
        separated=~((a>0)&(b>0)).any(axis=1)
        for i,key in enumerate(METRICS):
            arr=z[:,:,i]
            q=membership(arr,s*k/10)
            out[(rid,key,'pooled_spearman')]=corr(ranks[:,:,i],ranks[:,:,col])
            out[(rid,key,'within_setting_rank_r')]=corr(rs[:,:,:,i].reshape(n,-1),rs[:,:,:,col].reshape(n,-1))
            out[(rid,key,'within_source_rank_r')]=corr(rw[:,:,:,i].reshape(n,-1),rw[:,:,:,col].reshape(n,-1))
            out[(rid,key,'quartile_auc')]=np.where(separated,auc_from_membership(arr,a,b),np.nan)
            out[(rid,key,'lowest_score_10pct_precision')]=(q*a).sum(axis=1)/q.sum(axis=1)
        for stat in ['pooled_spearman','quartile_auc','lowest_score_10pct_precision','within_setting_rank_r']:
            out[(rid,'F_minus_S',stat)]=out[(rid,'F',stat)]-out[(rid,'S',stat)]
        if secondary:
            for pair_index,strength in enumerate([.5,.65,.75]):
                pair=cubes[:,:,2*pair_index+1,col]-cubes[:,:,2*pair_index,col]
                out[(rid,f'{strength:.2f}','paired_rating_difference')]=pair.mean(axis=1)
    return out

def icc_absolute_agreement_batch(y):
    """Two-way mixed-effects absolute-agreement ICC(A,1) and ICC(A,k).

    Input has shape (bootstrap replicates, subjects, raters). The mean-measure
    coefficient estimates the reliability of the average across all raters.
    """
    _,n,k=y.shape
    grand=y.mean(axis=(1,2),keepdims=True)
    rowmean=y.mean(axis=2,keepdims=True)
    colmean=y.mean(axis=1,keepdims=True)
    ms_subject=k*np.sum((rowmean-grand)**2,axis=(1,2))/(n-1)
    ms_rater=n*np.sum((colmean-grand)**2,axis=(1,2))/(k-1)
    residual=y-rowmean-colmean+grand
    ms_error=np.sum(residual**2,axis=(1,2))/((n-1)*(k-1))
    icc_single=(ms_subject-ms_error)/(ms_subject+(k-1)*ms_error+k*(ms_rater-ms_error)/n)
    icc_mean=(ms_subject-ms_error)/(ms_subject+(ms_rater-ms_error)/n)
    return icc_single,icc_mean

def interrater_reliability(data,samples):
    """ICC estimates with the same stratified source-cluster bootstrap as the main analysis."""
    sample_rows=(samples[:,:,None]*6+np.arange(6)[None,None,:]).reshape(len(samples),720)
    dimensions=[
        ('Type and form','expert_type'),
        ('Component relationships','expert_struct'),
        ('Material appearance','expert_mat'),
        ('Aesthetics and integration','expert_aes'),
        ('Four-dimension composite','expert_composite'),
    ]
    rows=[]
    for label,field in dimensions:
        ratings=np.column_stack([data[f'{round_id}_{field}'].to_numpy(float) for round_id in ROUNDS])
        point_single,point_mean=icc_absolute_agreement_batch(ratings[None,:,:])
        boot_single,boot_mean=icc_absolute_agreement_batch(ratings[sample_rows])
        for measure,point,boot in [
            ('ICC(A,1)',float(point_single[0]),boot_single),
            ('ICC(A,4)',float(point_mean[0]),boot_mean),
        ]:
            low,high=np.quantile(boot,[.025,.975])
            rows.append(dict(dimension=label,measure=measure,estimate=point,ci95_low=low,ci95_high=high,
                             n_sources=120,n_reconstructions=720,n_experts=4,bootstrap_replicates=len(samples)))
    return pd.DataFrame(rows)

def summary(cube):
    val=stats(cube[None,...],len(METRICS))
    rng=np.random.default_rng(SEED)
    samples=(rng.integers(0,SOURCES_PER_CLASS,size=(BOOTSTRAP,CLASS_COUNT,SOURCES_PER_CLASS))+
             (np.arange(CLASS_COUNT)*SOURCES_PER_CLASS)[None,:,None]).reshape(BOOTSTRAP,-1)
    sim={key:[] for key in val}
    for ix in np.array_split(samples,50):
        for key,item in stats(cube[ix],len(METRICS)).items():
            sim[key].extend(item)
    out=[]
    for (review,metric,stat),point in val.items():
        a=np.array(sim[review,metric,stat])
        valid=a[np.isfinite(a)]
        est=float(point[0])
        valid_fraction=len(valid)/BOOTSTRAP
        if np.isfinite(est) and (valid_fraction>=.98 or stat!='quartile_auc'):
            lo,hi=np.quantile(valid,[.025,.975])
            status='estimated'
        else:
            assert stat=='quartile_auc'
            lo=hi=np.nan
            status='not estimated: fewer than 98% of bootstrap replicates had distinct quartile boundaries'
        out.append(dict(review=review,metric=metric,statistic=stat,estimate=est,ci95_low=lo,ci95_high=hi,
                        n_bootstrap_valid=len(valid),n_sources=len(cube),n_reconstructions=len(cube)*6,status=status))
    return pd.DataFrame(out), samples

def self_check():
    for x in [np.array([[1.,2,3,4,5,6,7,8]]),np.array([[1.,1,1,1,1,1,1,2]])]:
        neg,pos=membership(x,2),membership(x,2,True)
        np.testing.assert_allclose(neg.sum(),2); np.testing.assert_allclose(pos.sum(),2)
        m=np.array([[2.,1,3,3,1,1,2,2]])
        dif=m[0,:,None]-m[0,None,:]
        w=pos[0,:,None]*neg[0,None,:]
        np.fill_diagonal(w,0)
        expected=((np.sign(dif)+1)*.5*w).sum()/w.sum()
        np.testing.assert_allclose(auc_from_membership(m,neg,pos),expected)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',required=True,type=Path)
    ap.add_argument('--similarity',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    self_check()
    data,cols,hashes=load(args.root,args.similarity)
    cube=data[cols].to_numpy().reshape(120,6,-1)
    s,samples=summary(cube)
    def save(df,name):
        df.to_csv(args.out/name,encoding='utf-8-sig',index=False,float_format='%.9f')
    save(data,'joined_rating_scores.csv')
    save(data[['task_id','source_id','prompt_type','denoise','psnr_db','ssim']],'external_similarity_input.csv')
    save(s,'external_visual_estimates.csv')
    descr=[]; conds=[]; disagreement=[]; ties=[]
    for rid in ROUNDS:
        col=rid+'_expert_composite'
        r=data[col]
        lo,hi=np.sort(r.to_numpy())[[179,540]]
        a=membership(r.to_numpy()[None,:],180)[0]
        ties.append(dict(review=rid,bottom_boundary=lo,top_boundary=hi,low_boundary_ties=int(r.eq(lo).sum()),
                         n_sources_all_six_equal=int(data.groupby('source_id')[col].nunique().eq(1).sum()),
                         bottom_quartile_mass=a.sum(),below_low_boundary=int(r.lt(lo).sum())))
        f_queue=data.F_feature.lt(data.F_feature.nsmallest(72).iloc[-1])
        f_boundary=data.F_feature.eq(data.F_feature.nsmallest(72).iloc[-1])
        q=f_queue.astype(float)+f_boundary.astype(float)*(72-f_queue.sum())/f_boundary.sum()
        check=float((q*a).sum()/72)
        np.testing.assert_allclose(check,s.query("review==@rid and metric=='F' and statistic=='lowest_score_10pct_precision'").estimate.iloc[0])
    for dim in [*DIM,'expert_composite']:
        for i in range(len(ROUNDS)):
            for j in range(i+1,len(ROUNDS)):
                first,second=ROUNDS[i],ROUNDS[j]
                a,b=(data[r+'_'+dim].to_numpy() for r in (first,second))
                rr=corr(rankdata(a)[None,:],rankdata(b)[None,:])[0]
                ar,br=rankdata(a.reshape(120,6),axis=0)-60.5,rankdata(b.reshape(120,6),axis=0)-60.5
                disagreement.append(dict(evaluator_1=first,evaluator_2=second,dimension=dim,
                    rank_r=rr,within_setting_rank_r=corr(ar.reshape(1,-1),br.reshape(1,-1))[0],
                    mean_diff_evaluator_2_minus_evaluator_1=(b-a).mean()))
        for r in ROUNDS:
            x=data[r+'_'+dim].to_numpy()
            descr.append(dict(review=r,dimension=dim,mean=x.mean(),sd=x.std(ddof=1),min=x.min(),max=x.max(),distinct_scores=len(np.unique(x))))
    for (p,d),g in data.groupby(['prompt_type','denoise']):
        for r in ROUNDS:
            col=r+'_expert_composite'
            for m,v in METRICS.items():
                c=corr(rankdata(g[v].to_numpy())[None,:],rankdata(g[col].to_numpy())[None,:])[0]
                conds.append(dict(review=r,prompt_type=p,denoise=d,metric=m,spearman=c,n_sources=len(g)))
    save(pd.DataFrame(descr),'rating_descriptives.csv')
    save(pd.DataFrame(disagreement),'between_review_diagnostics.csv')
    reliability=interrater_reliability(data,samples)
    save(reliability,'interrater_reliability.csv')
    pairwise=s.query("review == 'between_reviews' and statistic == 'pooled_spearman'").copy()
    pairwise['evaluator_1']=pairwise.metric.str.extract(r'^(RATER_\d+)_vs_')[0]
    pairwise['evaluator_2']=pairwise.metric.str.extract(r'_vs_(RATER_\d+)$')[0]
    save(pairwise[['evaluator_1','evaluator_2','estimate','ci95_low','ci95_high','n_sources','n_reconstructions']].rename(
        columns={'estimate':'spearman_rho'}),'expert_rank_associations.csv')
    save(pd.DataFrame(conds),'by_condition_rank_correlation.csv')
    save(pd.DataFrame(ties),'rating_ties_diagnostics.csv')
    metadata=dict(n_sources=120,n_reconstructions=720,conditions=6,classes=12,
                  n_N_zero=13,boot_replicates=BOOTSTRAP,seed=SEED,source_sampling='stratified by building class, all six conditions kept',
                  icc_model='two-way mixed-effects, absolute agreement; ICC(A,1) and ICC(A,4)',
                  tie_policy='Mean ranks; fractional bottom quartile and 10% queue cutoff memberships. Quartile AUC is not estimated when the rating cutoffs coincide; score ties count as half in AUC.',
                  input_sha256=hashes, python=sys.version.split()[0],numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__)
    (args.out/'analysis_manifest.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(s.query("metric in ['F','S','PSNR','SSIM','F_minus_S'] and statistic != 'within_source_rank_r'").round(3).to_string(index=False))
    print(pd.DataFrame(descr).query("dimension=='expert_composite'").round(3).to_string(index=False))
    print(reliability.round(3).to_string(index=False))
    print(s.query("statistic == 'paired_rating_difference'").round(3).to_string(index=False))

if __name__=='__main__':
    main()
