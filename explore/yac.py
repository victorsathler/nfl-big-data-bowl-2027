import polars as pl, numpy as np, pandas as pd, glob, os, warnings, traceback
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from sklearn.model_selection import GroupKFold, cross_val_predict
import statsmodels.formula.api as smf
warnings.filterwarnings('ignore')
D=os.environ.get('BDB') or os.path.dirname(glob.glob('/kaggle/input/**/players.csv',recursive=True)[0]); N=['NA','']; K=['game_id','play_id','nfl_id']; C=pl.col
def main():
    py=pd.read_csv(D+'/players.csv'); cr=pd.read_csv(D+'/combine_results.csv')
    c=pl.read_csv(D+'/combine_tracking.csv',null_values=N,infer_schema_length=100000).filter((C('entity_type')=='PLAYER')&(C('drill_type')=='FORTY_YARD_DASH')).sort('event_id','time')
    f=c.group_by('event_id','nfl_id').agg(C('s').max().alias('v40')).group_by('nfl_id').agg(C('v40').max()).to_pandas()
    P=cr.merge(py[['nfl_id','display_name','draft_overall_pick']],on='nfl_id').merge(f,on='nfl_id',how='left'); P['pick']=P.draft_overall_pick.fillna(270); P['mom']=P.v40*P.combine_weight
    gm=pl.read_csv(D+'/games.csv').filter(C('season_type')=='REG').select('game_id','season')
    pp=pl.read_csv(D+'/player_play.csv',null_values=N,infer_schema_length=400000).join(gm,on='game_id')
    rec=pp.filter(C('target')&(C('pass_result')=='C')&C('yards_after_catch').is_not_null()&(C('play_nullified_by_penalty')!='Y'))
    Q=[]
    for y in (2023,2024,2025):
        Q.append(pl.scan_csv(f'{D}/game_tracking_{y}.csv',null_values=N,infer_schema_length=100000).select(*K,'time','x','y','s','event').join(rec.lazy().select(K),on=K,how='semi').collect())
    Q=pl.concat(Q).unique([*K,'time'],keep='first').sort(*K,'time').with_columns(pl.int_range(pl.len()).over(K).alias('i'))
    ev=lambda nm,*n: Q.filter(C('event').is_in(list(n))).group_by(K).agg(C('i').min().alias(nm))
    q=ev('ic','pass_outcome_caught').join(ev('fc','first_contact'),on=K,how='left').join(ev('en','tackle','out_of_bounds','touchdown','fumble','pass_outcome_touchdown'),on=K,how='left')
    Q=Q.join(q,on=K).with_columns((C('i')-C('ic')).alias('k'))
    at=lambda col,j,n: C(col).filter(C('k')==j).first().alias(n)
    S=Q.group_by(K).agg(at('x',0,'x0'),at('y',0,'y0'),at('x',-3,'xa'),at('x',2,'xb'),at('y',-3,'ya'),at('y',2,'yb'),at('s',0,'s0'),C('x').filter(C('i')==C('fc')).first().alias('xc'),C('x').filter(C('i')==C('en')).first().alias('xe'),((C('fc')-C('ic')).first()/10).alias('tc'),C('s').filter((C('k')>=0)&(C('k')<=10)).min().alias('lo'),C('s').filter((C('k')>=0)&(C('k')<=30)).max().alias('hi'))
    r=rec.join(S,on=K).to_pandas().merge(P[['nfl_id','combine_position','display_name','v40','forty','combine_weight','pick','mom','draft_year','vertical','broad_jump','ten_yd_split']],on='nfl_id')
    sg=np.where(r.play_direction=='right',1,-1); r['vx']=sg*(r.xb-r.xa)/.5; r['vy']=(r.yb-r.ya).abs()/.5
    r['ang']=np.degrees(np.arctan2(r.vy,r.vx)); r['ybc']=sg*(r.xc-r.x0); r['trkyac']=sg*(r.xe-r.x0); r['yac']=r.yards_after_catch; r['xyac']=r.expected_yards_after_catch; r['oe']=r.yac-r.xyac
    r['side']=np.minimum(r.y0,53.33-r.y0); r['togoal']=np.where(sg>0,110-r.x0,r.x0-10); r['sep']=r.separation_at_pass_forward
    r=r[r.vx.notna()]; print('n',len(r),'xyac null',int(r.xyac.isna().sum()),'fc null',int(r.fc.isna().sum()) if 'fc' in r else int(r.xc.isna().sum()),'cor yac trk',round(r[['yac','trkyac']].corr().iloc[0,1],2)); print(r.groupby('combine_position').agg(n=('yac','size'),pl=('nfl_id','nunique'),yac=('yac','mean'),x=('xyac','mean'),ybc=('ybc','mean')).round(2).to_dict('index'))
    for c_ in ('route_ran','team_coverage_man_zone'): r[c_]=r[c_].astype('category')
    F=['pass_length','sep','side','togoal','ang','yards_to_go','down','route_ran','team_coverage_man_zone']
    r=r[r.xyac.notna()].reset_index(drop=True); X=r[F].copy()
    for c_ in ('route_ran','team_coverage_man_zone'): X[c_]=X[c_].cat.codes
    m=HGB(max_iter=150,learning_rate=.05,max_leaf_nodes=8,min_samples_leaf=40,loss='squared_error',random_state=0)
    r['own']=cross_val_predict(m,X,r.yac.clip(upper=25),cv=GroupKFold(10),groups=r.nfl_id); r['oo']=r.yac.clip(upper=25)-r.own; r['oc']=(r.yac.clip(upper=25)-r.xyac.clip(upper=25))
    print('fit cor own',round(np.corrcoef(r.own,r.yac)[0,1],2),'ngs',round(np.corrcoef(r.xyac,r.yac)[0,1],2),'own~ngs',round(np.corrcoef(r.own,r.xyac)[0,1],2))
    r['yaco']=np.where(r.ybc.notna(),r.yac-r.ybc,np.nan); r['bc']=r.ybc.clip(-3,25); r['ac']=r.yaco.clip(-3,25); r['hit']=r.ybc.notna().astype(float)
    W=r[r.combine_position=='WR'].copy()
    def pt(df,o,v,mn=15):
        g=df[df[v].notna()].groupby('nfl_id').agg(o=(o,'mean'),n=(o,'count'),v=(v,'first')); g=g[g.n>=mn]; s=spearmanr(g.v,g.o); return f'{s[0]:.2f}(p{s[1]:.3f},n{len(g)})'
    for o in ('yac','xyac','oc','own','oo','bc','ac','s0','ang','pass_length','tc','lo','hi'): print('WR',o,*[f'{v}:{pt(W,o,v)}' for v in ('v40','forty','ten_yd_split','combine_weight','mom','broad_jump','vertical','pick')])
    T=r[r.combine_position=='TE']; print('TE oc',*[f'{v}:{pt(T,"oc",v,10)}' for v in ('v40','forty','combine_weight','mom')]); 
    for v in ('v40','combine_weight','mom','forty'): W['z_'+v]=(W[v]-W[v].mean())/W[v].std()
    def mix(df,fm,tag):
        d=df.dropna(subset=['z_v40','z_combine_weight']).copy()
        if len(d)<80 or d.nfl_id.nunique()<8: return print(tag,'skip',len(d))
        o=smf.mixedlm(fm,d,groups=d.nfl_id).fit(reml=True); print(tag,len(d),d.nfl_id.nunique(),{k:(round(o.params[k],2),round(o.bse[k],2),round(o.pvalues[k],3)) for k in o.params.index if k.startswith('z_') or 'z_' in k})
    mix(W,'oc~z_v40','WR ngsOE speed'); mix(W,'oc~z_v40+z_combine_weight','WR ngsOE'); mix(W,'oo~z_v40+z_combine_weight','WR ownOE'); mix(W,'yac~z_v40+z_combine_weight+pass_length','WR raw')
    for y in (2023,2024,2025): mix(W[W.draft_year==y],'oc~z_v40+z_combine_weight',f'class{y}')
    W['ab']=pd.cut(W.ang,[-1,45,100,181],labels=['up','lat','back']).astype(str)
    for a in ('up','lat','back'): mix(W[W.ab==a],'oc~z_v40+z_combine_weight','ang '+a)
    W['db']=pd.cut(W.pass_length,[-20,0,5,12,80],labels=['behind','short','mid','deep']).astype(str)
    for a in ('behind','short','mid','deep'): 
        if (W.db==a).sum()>80: mix(W[W.db==a],'oc~z_v40+z_combine_weight','depth '+a+' xy%.1f y%.1f'%(W[W.db==a].xyac.mean(),W[W.db==a].yac.mean()))
    d=W[W.bc.notna()]; mix(d,'bc~z_v40+z_combine_weight+xyac+pass_length','before contact'); mix(d,'ac~z_v40+z_combine_weight+xyac+pass_length','after contact')
    g=W.groupby(['nfl_id','display_name']).agg(n=('oc','size'),oe=('oc','mean'),oo=('oo','mean'),v=('v40','first'),w=('combine_weight','first')).query('n>=40').sort_values('oe').round(2).reset_index().drop(columns='nfl_id'); print(g.head(9).values.tolist(),g.tail(9).values.tolist())
try: main()
except Exception: print(traceback.format_exc()[-1500:])
