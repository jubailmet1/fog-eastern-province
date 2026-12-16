#!/usr/bin/env python3
"""Dawn-fog probability forecast for Eastern Province airports (OEDF, OEDR, OEAH, OEPA).
Usage: python3 forecast.py [--asof "YYYY-MM-DD HH"]   (UTC; default: now)
Needs: requests, eccodes, numpy, pandas, lightgbm, scikit-learn; models in fog_models.pkl.
Data: METAR (Iowa Mesonet), GFS (noaa-gfs-bdp-pds), GEFS mean/spread (noaa-gefs-pds)."""
import sys, io, os, json, pickle, time, threading, argparse, warnings
import numpy as np, pandas as pd, requests, eccodes
warnings.filterwarnings('ignore')
HERE=os.path.dirname(os.path.abspath(__file__))
S=['OEDF','OEDR','OEAH','OEPA']
LL={'OEDF':(26.47,49.80),'OEDR':(26.27,50.15),'OEAH':(25.29,49.49),'OEPA':(27.90,45.53)}
NAME={'OEDF':'الملك فهد الدولي','OEDR':'الظهران','OEAH':'الأحساء','OEPA':'حفر الباطن'}
RNG={0:(4,9),1:(10,15),2:(22,27)}
LK=threading.Lock(); SES=requests.Session()
def get(url,hdr=None):
    for i in range(4):
        try:
            r=SES.get(url,headers=hdr,timeout=40)
            if r.status_code in (200,206): return r.content
            if r.status_code==404: return None
        except Exception: pass
        time.sleep(1+i)
    return None
# ---------- observations ----------
def load_obs(asof):
    st=(asof-pd.Timedelta(days=12)); out={}
    for s in S:
        u=(f"https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station={s}&data=vsby&data=tmpf&data=dwpf&data=relh&data=drct&data=sknt&data=alti&data=skyc1&data=wxcodes"
           f"&year1={st.year}&month1={st.month}&day1={st.day}&year2={asof.year}&month2={asof.month}&day2={asof.day+1 if asof.day<28 else asof.day}&tz=Etc/UTC&format=onlycomma&latlon=no&missing=M&trace=T&direct=no&report_type=3&report_type=4")
        raw=get(u); d=pd.read_csv(io.BytesIO(raw),na_values='M',low_memory=False)
        d['valid']=pd.to_datetime(d.valid); d=d[d.valid<=asof+pd.Timedelta(minutes=59)].sort_values('valid')
        d['t']=d.valid.dt.floor('h'); d=d.groupby('t').first()
        d=d.reindex(pd.date_range(st.floor('D'),asof.floor('h'),freq='h'))
        d['wx']=d.wxcodes.fillna('')
        d['fog']=((d.vsby<1)&(d.wx.str.contains('FG|BR')|((d.tmpf-d.dwpf)<=3.6))).astype(float); d.loc[d.vsby.isna(),'fog']=np.nan
        d['dd']=d.tmpf-d.dwpf; d['wsin']=np.sin(np.deg2rad(d.drct))*d.sknt; d['wcos']=np.cos(np.deg2rad(d.drct))*d.sknt; d['ls']=np.log1p(d.vsby)
        out[s]=d
    return out
base=['ls','tmpf','dwpf','dd','relh','sknt','wsin','wcos','alti']
def obs_feats(D,s):
    X=pd.DataFrame(index=D[s].index)
    for k in S:
        d=D[k]; p='' if k==s else k+'_'; cols=base if k==s else ['ls','dd','relh','sknt']
        for c in cols: X[p+c]=d[c]
        if k==s:
            for L in (1,3,6,12,24):
                for c in ['ls','dd','tmpf','alti']: X[f'{c}_d{L}']=d[c]-d[c].shift(L)
            X['fog_24max']=d.fog.rolling(24,min_periods=1).max(); X['fog_72max']=d.fog.rolling(72,min_periods=1).max(); X['min_ls_12']=d.ls.rolling(12,min_periods=1).min()
    h=X.index.hour; doy=X.index.dayofyear
    X['hs']=np.sin(2*np.pi*h/24);X['hc']=np.cos(2*np.pi*h/24);X['ds']=np.sin(2*np.pi*doy/365);X['dc']=np.cos(2*np.pi*doy/365)
    return X
# ---------- GFS ----------
NM={('VIS','surface'):'vis',('TMP','925 mb'):'t925',('RH','925 mb'):'rh925',('TMP','1000 mb'):'t1000',('RH','1000 mb'):'rh1000',('TMP','2 m above ground'):'t2',('DPT','2 m above ground'):'d2',('RH','2 m above ground'):'rh2',('UGRD','10 m above ground'):'u10',('VGRD','10 m above ground'):'v10',('TCDC','entire atmosphere'):'tcc',('HPBL','surface'):'hpbl',('TMP','surface'):'tskin'}
NG={('TMP','2 m above ground'):'t2',('RH','2 m above ground'):'rh2',('UGRD','10 m above ground'):'u10',('VGRD','10 m above ground'):'v10',('RH','925 mb'):'rh925',('TMP','925 mb'):'t925',('RH','1000 mb'):'rh1000'}
def grib(base,nm,shape,sl):
    idx=get(base+'.idx')
    if idx is None: return None
    L=[l.split(':') for l in idx.decode().strip().split('\n')]; offs=[int(l[1]) for l in L]
    want=[n for n,l in enumerate(L) if (l[3],l[4]) in nm and 'ave' not in l[5]]
    groups=[]
    for n in want:
        if groups and n==groups[-1][-1]+1: groups[-1].append(n)
        else: groups.append([n])
    out={}
    for g in groups:
        s=offs[g[0]]; e=offs[g[-1]+1]-1 if g[-1]+1<len(L) else ''
        data=None
        for _ in range(4):
            data=get(base,{'Range':f'bytes={s}-{e}'})
            if data is not None and (e=='' or len(data)==e-s+1): break
            data=None
        if data is None: return None
        for n in g:
            a=offs[n]-s; b=(offs[n+1]-s) if n+1<len(L) else len(data)
            with LK:
                m=eccodes.codes_new_from_message(data[a:b]); v=eccodes.codes_get_values(m).reshape(shape); eccodes.codes_release(m)
            out[nm[(L[n][3],L[n][4])]]=v[sl].astype(np.float32)
    return out
_cache={}
def gfs(cs,lead):
    k=('gfs',cs,lead)
    if k not in _cache:
        d,c=cs[:8],int(cs[8:]); _cache[k]=grib(f'https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{d}/{c:02d}/atmos/gfs.t{c:02d}z.pgrb2.1p00.f{lead:03d}',NM,(181,360),(slice(58,71),slice(42,59)))
    return _cache[k]
def gefs(cs,lead,prod):
    k=('gefs',cs,lead,prod)
    if k not in _cache:
        d,c=cs[:8],int(cs[8:]); _cache[k]=grib(f'https://noaa-gefs-pds.s3.amazonaws.com/gefs.{d}/{c:02d}/atmos/pgrb2ap5/ge{prod}.t{c:02d}z.pgrb2a.0p50.f{lead:03d}',NG,(361,720),(slice(116,141),slice(84,117)))
    return _cache[k]
def pt(a,lat,lon):
    i=32-lat; j=lon-42; i0=int(np.floor(i)); j0=int(np.floor(j)); u=i-i0; v=j-j0
    return (1-u)*(1-v)*a[i0,j0]+(1-u)*v*a[i0,j0+1]+u*(1-v)*a[i0+1,j0]+u*v*a[i0+1,j0+1]
def box(a,la0,la1,lo0,lo1): return float(np.nanmean(a[int(32-la1):int(32-la0)+1,int(lo0-42):int(lo1-42)+1]))
def fields(g,s):
    la,lo=LL[s]; d={k:float(pt(g[k],la,lo)) for k in g}
    d['wspd']=np.hypot(d['u10'],d['v10']); d['dd2']=d['t2']-d['d2']; d['inv']=d['t925']-d['t2']; d['skin']=d['t2']-d['tskin']
    d['wsin']=d['u10']/(d['wspd']+.1); d['wcos']=d['v10']/(d['wspd']+.1)
    d['gulf_dsst']=box(g['d2']-g['tskin'],25,29,50,53); d['gulf_rh']=box(g['rh2'],25,29,50,53); d['gulf_ts']=box(g['tskin'],25,29,50,53)
    d['inl_rh']=box(g['rh2'],24,30,45,49); d['inl_dd']=box(g['t2']-g['d2'],24,30,45,49)
    d['reg_u']=box(g['u10'],24,30,46,54); d['reg_v']=box(g['v10'],24,30,46,54); d['reg_tcc']=box(g['tcc'],24,30,46,54)
    d['gulf_dd925']=box(g['t925'],25,29,50,53)-box(g['t2'],25,29,50,53)
    return d
def ptg(a,lat,lon):
    i=(90-lat)/0.5-116; j=lon/0.5-84; i0=int(np.floor(i)); j0=int(np.floor(j)); u=i-i0; v=j-j0
    return (1-u)*(1-v)*a[i0,j0]+(1-u)*v*a[i0,j0+1]+u*(1-v)*a[i0+1,j0]+u*v*a[i0+1,j0+1]
def boxg(a,la0,la1,lo0,lo1): return float(np.nanmean(a[int((90-la1)/.5-116):int((90-la0)/.5-116)+1,int(lo0/.5-84):int(lo1/.5-84)+1]))
def dew(t,rh):
    tc=t-273.15; a=np.log(np.clip(rh,1,100)/100)+17.62*tc/(243.12+tc); return 243.12*a/(17.62-a)+273.15
def f2k(f): return (f-32)*5/9+273.15
def build_row(s,V,c,lead,D,X):
    cs=c.strftime('%Y%m%d%H'); lf=3*(lead//3); lc=3*((lead+2)//3); w=(lead-lf)/3.0
    g1,g2,ga=gfs(cs,lf),gfs(cs,lc),gfs(cs,0)
    if g1 is None or g2 is None or ga is None or c not in X.index or pd.isna(X.loc[c,'ls']): return None
    gv={k:(1-w)*g1[k]+w*g2[k] for k in g1}
    r={'st':S.index(s),'lead':lead,'hr':V.hour}
    for col in X.columns: r['o_'+col]=X.loc[c,col]
    fv=fields(gv,s); fa=fields(ga,s)
    for k,v in fv.items(): r['g_'+k]=v
    for k in ('t2','d2','rh2','tcc','wspd','dd2','tskin','gulf_dsst','gulf_rh'): r['chg_'+k]=fv[k]-fa[k]
    ob=D[s].loc[c]; bt=f2k(ob.tmpf)-fa['t2']; bd=f2k(ob.dwpf)-fa['d2']
    r.update(b_t=bt,b_d=bd,bc_t2=fv['t2']+bt,bc_d2=fv['d2']+bd); r['bc_dd']=r['bc_t2']-r['bc_d2']; r['bc_dd_half']=fv['t2']+bt/2-(fv['d2']+bd/2)
    la,lo=LL[s]
    for prod,pre in (('avg','e_'),('spr','s_')):
        a=gefs(cs,lf,prod); b=gefs(cs,lc,prod)
        if a is None or b is None: return None
        g={k:(1-w)*a[k]+w*b[k] for k in a}
        for k in g: r[pre+k]=float(ptg(g[k],la,lo))
        if prod=='avg': r['e_gulf_rh']=boxg(g['rh2'],25,29,50,53); r['e_inl_rh']=boxg(g['rh2'],24,30,45,49)
    r['e_dd2']=r['e_t2']-dew(r['e_t2'],r['e_rh2']); r['e_wspd']=np.hypot(r['e_u10'],r['e_v10'])
    r['d_rh2']=r['e_rh2']-r['g_rh2']; r['d_t2']=r['e_t2']-r['g_t2']; r['e_bc_dd']=r['e_dd2']-0.5*(r['b_t']-r['b_d'])
    return r
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--asof',default=None); ap.add_argument('--json',default=None); a=ap.parse_args()
    asof=pd.Timestamp(a.asof) if a.asof else pd.Timestamp.utcnow().tz_localize(None).floor('h')
    M=pickle.load(open(os.path.join(HERE,'fog_models.pkl'),'rb'))
    if asof.month not in (10,11,12,1,2,3,4): print('تنبيه: النموذج مدرَّب على أشهر أكتوبر–أبريل فقط، النتائج خارج الموسم غير موثوقة.')
    D=load_obs(asof); XS={s:obs_feats(D,s) for s in S}
    day=asof.floor('D') if asof.hour<5 else asof.floor('D')+pd.Timedelta(days=1)
    Vs=[day+pd.Timedelta(hours=h) for h in range(8) if day+pd.Timedelta(hours=h)>asof]
    res={s:{} for s in S}
    for s in S:
        for cls in (0,1,2):
            ps=[];hrs=[]
            for V in Vs:
                lo,hi=RNG[cls]; c=None
                for lead in range(lo,hi+1):
                    cc=V-pd.Timedelta(hours=lead)
                    if cc.hour%6==0: c=cc; break
                if c is None or c>asof-pd.Timedelta(hours=5) or c<asof-pd.Timedelta(hours=11): continue
                row=build_row(s,V,c,lead,D,XS[s])
                if row is None: continue
                m=M[cls]; x=pd.DataFrame([row]).reindex(columns=m['cols'])
                p=float(np.mean([mm.predict_proba(x)[:,1][0] for mm in m['models']])); ps.append(p); hrs.append(V.hour)
            if ps:
                mx=max(ps); lvl='مرتفع' if mx>=M[cls]['t_far'] else ('متوسط' if mx>=M[cls]['t_csi'] else 'منخفض')
                res[s][cls]=dict(p=round(mx,3),level=lvl,hours=hrs,t_csi=round(M[cls]['t_csi'],3),t_far=round(M[cls]['t_far'],3))
    print(f"إصدار: {asof:%Y-%m-%d %H}Z | نافذة الفجر: {day:%Y-%m-%d} 00–07Z (03–10 بتوقيت الرياض)")
    nm={0:'~6 ساعات',1:'~12 ساعة',2:'~24 ساعة'}
    for s in S:
        print(f"\n{s} {NAME[s]}")
        for cls,r in res[s].items(): print(f"  {nm[cls]}: احتمال أعلى {r['p']:.2f} → {r['level']} (ساعات UTC: {r['hours']}, عتبة متوسط≥{r['t_csi']}, مرتفع≥{r['t_far']})")
        if not res[s]: print('  لا تتوفر دورة نموذج مناسبة بعد')
    if a.json:
        out={'asof':str(asof),'window':str(day),'names':NAME,'result':res}
        json.dump(out,open(a.json,'w'),ensure_ascii=False,indent=1)
        log=os.path.join(HERE,'..','data','dawn_fog_log.jsonl'); os.makedirs(os.path.dirname(log),exist_ok=True)
        open(log,'a').write(json.dumps(out,ensure_ascii=False)+'\n')
if __name__=='__main__': main()
