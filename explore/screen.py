import polars as pl, numpy as np, pandas as pd, glob, os, warnings, traceback
from scipy.stats import spearmanr, t as T
import statsmodels.formula.api as smf
warnings.filterwarnings('ignore')
D=os.environ.get('BDB') or os.path.dirname(glob.glob('/kaggle/input/**/players.csv',recursive=True)[0]); N=['NA','']; K=['game_id','play_id','nfl_id']
def ps(x,y,Z):
    d=pd.concat([x,y,Z],axis=1).dropna()
    if len(d)<15: return np.nan,np.nan,len(d)
    R=d.rank().values; R=(R-R.mean(0))/R.std(0); A=np.c_[np.ones(len(R)),R[:,2:]]
    f=lambda v: v-A@np.linalg.lstsq(A,v,rcond=None)[0]
    r=np.corrcoef(f(R[:,0]),f(R[:,1]))[0,1]; q=len(R)-2-Z.shape[1]
    return r,2*T.sf(abs(r*np.sqrt(q/(1-r*r))),q),len(R)
def main():
    py=pd.read_csv(D+'/players.csv'); cr=pd.read_csv(D+'/combine_results.csv')
    c=pl.read_csv(D+'/combine_tracking.csv',null_values=N,infer_schema_length=100000).filter(pl.col('entity_type')=='PLAYER').sort('event_id','time')
    e='event_id'
    c=c.with_columns(((pl.col('x').diff()**2+pl.col('y').diff()**2).sqrt().fill_null(0)).over(e).alias('d'),(pl.col('s').diff()*10).over(e).alias('at')).with_columns(pl.col('d').cum_sum().over(e).alias('L'))
    m=(pl.col('L')>=12)&(pl.col('L')<=35)
    a=c.group_by(e,'nfl_id','drill_type','drill_name','attempt').agg(pl.col('s').max().alias('pk'),pl.col('s').filter(m).mean().alias('mid'),pl.col('at').rolling_mean(3).max().alias('acc'),(-pl.col('at').rolling_mean(3).min()).alias('dec'),pl.col('s').mean().alias('avg')).to_pandas()
    M=['pk','mid','acc','dec','avg']
    f=a[a.drill_type=='FORTY_YARD_DASH'].groupby('nfl_id')[M].max().add_prefix('f_')
    P=cr.merge(py[['nfl_id','draft_overall_pick']],on='nfl_id').set_index('nfl_id').join(f); P['pick']=P.draft_overall_pick.fillna(270)
    gm=pl.read_csv(D+'/games.csv').filter(pl.col('season_type')=='REG').select('game_id','season')
    pp=pl.read_csv(D+'/player_play.csv',null_values=N,infer_schema_length=400000).join(gm,on='game_id').with_columns((pl.col('game_id').rank('dense').over('nfl_id')%2).alias('half'))
    rec=pp.filter(pl.col('target')&(pl.col('pass_result')=='C')&pl.col('rec_yards').is_not_null()).select(K)
    G=[];Q=[]
    for y in (2023,2024,2025):
        g=pl.scan_csv(f'{D}/game_tracking_{y}.csv',null_values=N,infer_schema_length=100000).select(*K,'time','s','event').join(gm.lazy().select('game_id'),on='game_id',how='semi').collect()
        G.append(g.filter(pl.col('s')<12.5).group_by(K).agg(pl.col('s').max().alias('gmax'))); Q.append(g.join(rec,on=K,how='semi').sort(*K,'time')); del g
    G=pl.concat(G); Q=pl.concat(Q).with_columns(pl.int_range(pl.len()).over(K).alias('i'))
    ev=lambda *n: Q.filter(pl.col('event').is_in(list(n))).group_by(K).agg(pl.col('i').min())
    q=ev('pass_arrived').rename({'i':'ic'}).join(ev('first_contact','tackle','out_of_bounds').rename({'i':'ix'}),on=K,how='left')
    Q=Q.join(q,on=K).with_columns((pl.col('i')-pl.col('ic')).alias('k'))
    S=Q.group_by(K).agg((pl.col('ix')-pl.col('ic')).first().alias('free'),*[pl.col('s').filter(pl.col('k')==j).first().alias(n) for j,n in ((-5,'b5'),(0,'s0'),(5,'p5'),(10,'p10'))],pl.col('s').filter(pl.col('k').is_between(0,8)).min().alias('lo'))
    pp=pp.join(G,on=K,how='left').join(S,on=K,how='left'); d=pp.to_pandas()
    O={}
    def put(n,df,col,mn):
        v=df.groupby('nfl_id')[col].agg(['mean','count']); h=df.groupby(['nfl_id','half'])[col].agg(['mean','count'])
        w=h['mean'].where(h['count']>=mn/2).unstack().dropna(); r=w.corr().iloc[0,1] if len(w)>10 else np.nan
        O[n]=v['mean'].where(v['count']>=mn); print('OUT',n,'n',int(O[n].notna().sum()),'SB',round(2*r/(1+r),2),end=' | ')
    r=d[d.b5.notna()&d.p5.notna()&(d.b5>3)&d.expected_yards_after_catch.notna()&d.pass_length.notna()].copy()
    r['route_ran']=r.route_ran.fillna('NA'); r['sp']=r.separation_at_pass_forward.fillna(r.separation_at_pass_forward.median())
    r['yc']=(r.yards_after_catch-r.expected_yards_after_catch).clip(-8,15); r['keep']=r.p5-r.b5; r['fr']=r.free.clip(0,20).fillna(20)
    fm='b5+I(b5**2)+pass_length+I(pass_length**2)+C(route_ran)+sp+fr'
    mo=smf.ols('keep~'+fm,r).fit(); r['kx']=mo.resid; m2=smf.ols('s0~pass_length+I(pass_length**2)+C(route_ran)+sp',r).fit(); r['sx']=m2.resid
    print('rec',len(r),'r2',round(mo.rsquared,2),round(m2.rsquared,2),'corr kx~yc',round(r[['kx','yc']].corr().iloc[0,1],2),'sx~yc',round(r[['sx','yc']].corr().iloc[0,1],2))
    put('yacoe',r,'yc',15); put('keep',r,'kx',15); put('scat',r,'sx',15)
    rt=d[d.route_ran.notna()&d.pass_result.notna()].copy(); rt['ry']=rt.rec_yards.fillna(0); put('yprr',rt,'ry',100); put('sep',rt,'separation_at_pass_forward',60)
    rs=d[d.player_get_off.notna()&d.pass_result.notna()].copy(); rs['pr']=rs.time_to_pressure.notna().astype(float); put('press',rs,'pr',100); put('getoff',rs,'player_get_off',100)
    ol=d[d.pass_rushers_encountered.notna()].copy(); ol['pa']=(ol.pressure_allowed==True).astype(float); put('pallow',ol,'pa',150); put('ppk',ol,'peak_pressure_probability_allowed',150)
    O['snaps']=(d.groupby('nfl_id').size()/(2026-P.draft_year)).reindex(P.index).fillna(0)
    O['gspd']=d[d.gmax.notna()].groupby('nfl_id').gmax.agg(lambda v: np.sort(v)[-max(5,len(v)//50):].mean() if len(v)>=50 else np.nan)
    use={'WR':['yacoe','keep','scat','yprr','sep','snaps','gspd'],'TE':['yacoe','keep','scat','yprr','snaps','gspd'],'DB':['snaps','gspd'],'DL':['press','getoff','snaps','gspd'],'OL':['pallow','ppk','snaps','gspd']}
    sk=a[a.drill_type.str.startswith('SKILL')]; nt=ns=0; print()
    for pos,oo in use.items():
        ids=P.index[P.combine_position==pos]; X=P.loc[ids]
        for b in ('f_pk','f_acc','forty','combine_weight','pick'): print(pos,'BASE',b,*[f"{o}:{spearmanr(X[b],O[o].reindex(ids),nan_policy='omit')[0]:.2f}" for o in oo])
        for dn,s in sk[sk.nfl_id.isin(ids)].groupby('drill_name'):
            for k in M:
                w=s.pivot_table(index='nfl_id',columns='attempt',values=k); rel=np.nan
                if w.shape[1]>1 and len(w.dropna(subset=list(w.columns[:2])))>15: rel=w.iloc[:,:2].corr(method='spearman').iloc[0,1]
                v=s.groupby('nfl_id')[k].mean().reindex(ids)
                if v.notna().sum()<30: continue
                out=[]
                for o in oo:
                    p=ps(v,O[o].reindex(ids),X[['f_pk','combine_weight']])
                    if p[1]==p[1]: nt+=1; ns+=p[1]<.05
                    if p[1]<.05 or (dn.startswith('GAUNT') and k in('pk','mid')): out.append(f"{o}:{p[0]:.2f}(p{p[1]:.3f},n{p[2]})")
                if out: print(pos,dn[:22],k,'rel',round(rel,2),*out)
    print('tests',nt,'p<.05',ns,'expected',round(nt*.05))
try: main()
except Exception: print(traceback.format_exc()[-1500:])
