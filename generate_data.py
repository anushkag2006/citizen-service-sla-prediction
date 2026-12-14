"""Synthetic Delhi citizen-service request log (~800k rows).
Built to mimic the quirks in the brief: duplicate citizens (several mobile numbers; linkable through name + date of birth + masked ID),
office codes renamed mid-year, free-text status fields, missing values, and leakage columns."""
import os
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(42)
N = 800_000

districts = ["Central","East","New Delhi","North","North East","North West","Shahdara","South","South East","South West","West"]
d_w = np.array([.07,.10,.05,.08,.12,.13,.09,.10,.07,.10,.09])
services = {  # name: (sla_days, base_difficulty, share)
 "Birth Certificate":(7,-0.9,.10),"Death Certificate":(7,-0.8,.05),"Income Certificate":(10,0.0,.09),
 "Caste Certificate":(14,0.4,.07),"Domicile Certificate":(14,0.5,.07),"Ration Card New":(21,0.8,.06),
 "Ration Card Update":(14,0.1,.07),"Driving Licence":(15,0.2,.06),"Vehicle Registration":(15,0.1,.05),
 "Property Mutation":(30,1.3,.03),"Trade Licence":(21,0.9,.03),"Water Connection":(15,0.6,.05),
 "Electricity Name Change":(10,0.0,.05),"Old Age Pension":(21,0.7,.04),"Marriage Registration":(14,0.3,.04),
 "Senior Citizen Card":(10,-0.3,.03),"Disability Certificate":(30,1.1,.02),"Encumbrance Certificate":(21,0.8,.02),
 "Building Plan Approval":(45,1.5,.01),"Grievance - Sanitation":(7,-0.2,.03),"Grievance - Roads":(15,0.5,.03)}
snames = list(services); s_sla = np.array([services[s][0] for s in snames]); s_diff = np.array([services[s][1] for s in snames])
s_sh = np.array([services[s][2] for s in snames]); s_sh/=s_sh.sum()

n_off = 120
off_district = rng.choice(len(districts), n_off, p=d_w)
off_quality = rng.normal(0,0.5,n_off)           # latent office efficiency
off_staff = rng.integers(4,25,n_off)            # base staff
old_code = np.array([f"DL-{districts[d][:2].upper()}-{i:03d}" for i,d in enumerate(off_district)])
new_code = np.array([f"DLSC{i:04d}" for i in range(n_off)])
renamed = rng.random(n_off) < 0.35               # 35% of offices re-coded on 2026-01-01
RECODE_DATE = pd.Timestamp("2026-01-01")

start, end = pd.Timestamp("2025-01-01"), pd.Timestamp("2026-06-30")
days = (end-start).days+1
# seasonality: more load Oct-Nov (festival + certificates for admissions) 
day_w = np.array([1.0+0.35*(m in (6,7))+0.25*(m in (10,11)) for m in pd.date_range(start,end).month])
day_w *= np.array([0.35 if d>=5 else 1.0 for d in pd.date_range(start,end).dayofweek])
day_w/=day_w.sum()
day_idx = rng.choice(days,N,p=day_w)
off_w = off_staff/off_staff.sum()*0.6+0.4/n_off
off_idx = rng.choice(n_off,N,p=off_w/off_w.sum())
svc_idx = rng.choice(len(snames),N,p=s_sh)
sub_ts = start+pd.to_timedelta(day_idx,unit="D")+pd.to_timedelta(rng.integers(9*3600,18*3600,N),unit="s")
df = pd.DataFrame({"submitted_at":sub_ts,"_off":off_idx,"_svc":svc_idx,"_day":day_idx})
df = df.sort_values("submitted_at").reset_index(drop=True)
off_idx, svc_idx, day_idx = df["_off"].values, df["_svc"].values, df["_day"].values

# citizens: ~480k true people, each with 1-3 mobile numbers
n_cit = 480_000
cit = rng.integers(0,n_cit,N)
first = np.array(["Rahul","Priya","Amit","Neha","Vikram","Sunita","Rajesh","Anita","Suresh","Pooja","Manoj","Kavita","Deepak","Rekha","Sanjay","Meena","Arun","Seema","Vijay","Geeta"])
last = np.array(["Sharma","Verma","Gupta","Singh","Yadav","Kumar","Jain","Mishra","Khan","Chauhan","Aggarwal","Bansal","Tyagi","Saxena","Mehra"])
c_first = first[rng.integers(0,len(first),n_cit)]; c_last = last[rng.integers(0,len(last),n_cit)]
c_birth = rng.integers(1940,2008,n_cit); c_dist = rng.choice(len(districts),n_cit,p=d_w)
c_mob = rng.integers(7_000_000_000,9_999_999_999,n_cit)
alt_mob = rng.integers(7_000_000_000,9_999_999_999,n_cit)
multi = rng.random(n_cit)<0.22
use_alt = multi[cit] & (rng.random(N)<0.5)
df["mobile"] = np.where(use_alt, alt_mob[cit], c_mob[cit]).astype("int64")
nm = c_first[cit]+" "+c_last[cit]
typo = rng.random(N)<0.06
nm = np.where(typo, np.char.lower(nm.astype(str)), nm)
df["applicant_name"]=nm; df["birth_year"]=c_birth[cit]
df["birth_year"] = df["birth_year"].where(rng.random(N)>0.04)   # 4% missing
df["district"]=np.array(districts)[off_district[off_idx]]
# some citizens file in other district (res vs office) 
df["office_code"]=np.where((renamed[off_idx])&(df["submitted_at"]>=RECODE_DATE), new_code[off_idx], old_code[off_idx])
df["service_type"]=np.array(snames)[svc_idx]
df["channel"]=rng.choice(["Online","Counter","Mobile App","CSC Kiosk","Helpline"],N,p=[.38,.27,.15,.14,.06])
df["priority"]=rng.choice(["Normal","Urgent","Senior Citizen","Differently Abled"],N,p=[.80,.08,.09,.03])
df["docs_uploaded"]=rng.poisson(3,N).clip(0,9)
df["docs_uploaded"]=df["docs_uploaded"].astype(float).where(rng.random(N)>0.03)

# intake remarks (free text, known at submission)
remarks_opts = ["", "", "", "docs incomplete","documnts incomplete","Aadhaar not linked","address mismatch","URGENT - court case","needs field verification","  senior citizen ","photo unclear","resubmitted","fee paid offline"]
rem_p = np.array([.20,.20,.15,.07,.03,.05,.05,.02,.06,.04,.03,.04,.06]); rem_p/=rem_p.sum()
rem_idx = rng.choice(len(remarks_opts),N,p=rem_p)
df["intake_remarks"]=np.array(remarks_opts,dtype=object)[rem_idx]
df.loc[rng.random(N)<0.05,"intake_remarks"]=np.nan
flag_inc = np.isin(rem_idx,[3,4]); flag_fv=rem_idx==8; flag_add=rem_idx==6; flag_aad=rem_idx==5; flag_re=rem_idx==11

# office-day operational context (derived from simulated load) 
key = off_idx*days+day_idx
daily = np.bincount(key, minlength=n_off*days).reshape(n_off,days).astype(float)
cum = daily.cumsum(1)
arr7 = cum - np.concatenate([np.zeros((n_off,7)),cum[:,:-7]],1)
rel_load = arr7/ (arr7.mean(1,keepdims=True)+1e-9)
load = rel_load[off_idx,day_idx]*(off_staff.mean()/off_staff[off_idx])
df["staff_on_duty"]= np.maximum(1,(off_staff[off_idx]*(1-0.12*rng.random(N))-rng.binomial(2,.12,N)*(rng.random(N)<.4)).round()).astype(float)
df.loc[rng.random(N)<0.06,"staff_on_duty"]=np.nan

# prior behaviour of citizen (resubmissions) – latent
# true latent logit for breach
dow = df["submitted_at"].dt.dayofweek.values; mon = df["submitted_at"].dt.month.values
logit = (-1.55 + 0.95*s_diff[svc_idx] + 0.9*(load-1) - 0.9*off_quality[off_idx]
         + 0.55*flag_inc + 0.45*flag_fv + 0.35*flag_add + 0.3*flag_aad + 0.25*flag_re
         + 0.25*(dow>=3) + 0.30*(np.isin(mon,[10,11])) - 0.35*(df["priority"].values!="Normal")*(df["priority"].values!="Senior Citizen")
         - 0.12*np.nan_to_num(df["docs_uploaded"].values,nan=3) + 0.25*(df["channel"].values=="Counter")
         - 0.2*(df["channel"].values=="Online") + rng.normal(0,0.55,N))
# non-linear regional shock: South West gets worse after 2026-03 (drift)
shock = (df["district"].values=="South West")&(df["submitted_at"].values>=np.datetime64("2026-03-01"))
logit += 0.5*shock
p = 1/(1+np.exp(-logit))
breach = rng.random(N)<p
sla = s_sla[svc_idx]
# turnaround: breach -> sla + extra; else fraction of sla
extra = rng.gamma(2.0, 0.25*sla)
frac = rng.beta(4,3,N)
ta = np.where(breach, sla+np.ceil(extra)+rng.integers(0,2,N), np.maximum(1,np.round(frac*sla)))
df["sla_days"]=sla
df["closed_at"]=df["submitted_at"]+pd.to_timedelta(ta,unit="D")+pd.to_timedelta(rng.integers(0,86400,N),unit="s")
df["turnaround_days"]=ta
df["sla_breached"]=breach.astype(int)
fin = np.where(breach, rng.choice(["closed - delayed","Closed after escalation","closed(late)","DELAYED - closed"],N), rng.choice(["closed","Closed on time","closed - ok","CLOSED"],N))
df["final_status_text"]=fin
# 2% of requests still open at data cut-off: censored -> drop closed fields? keep as NaN
open_mask = df["closed_at"]>end+pd.Timedelta(days=1)
df.loc[open_mask,["closed_at","turnaround_days","final_status_text"]]=np.nan
# keep label only where outcome is known or SLA already passed
unknown = open_mask & (df["submitted_at"]+pd.to_timedelta(sla,unit="D")>end)
df.loc[unknown,"sla_breached"]=np.nan
# identity fields captured on the intake form: full date of birth and masked ID (last 4 digits).
# They come from a separate random stream so all other columns are unchanged.
rng2 = np.random.default_rng(2026)
c_bm, c_bd = rng2.integers(1,13,n_cit), rng2.integers(1,29,n_cit)
c_id4 = rng2.integers(0,10_000,n_cit)
dob = pd.to_datetime(dict(year=c_birth[cit], month=c_bm[cit], day=c_bd[cit])).dt.strftime("%Y-%m-%d")
df["date_of_birth"] = dob.where(df["birth_year"].notna())
df["id_last4"] = pd.Series([f"{k:04d}" for k in c_id4[cit]]).where(rng2.random(N)>0.08)   # 8% not captured
df["request_id"]=np.arange(1,N+1)
df=df.drop(columns=["_off","_svc","_day"])
df=df[["request_id","submitted_at","applicant_name","mobile","birth_year","date_of_birth","id_last4","district","office_code","service_type","channel","priority","docs_uploaded","intake_remarks","staff_on_duty","sla_days","closed_at","turnaround_days","final_status_text","sla_breached"]]
os.makedirs(os.path.join(HERE,"data"),exist_ok=True)
df.to_csv(os.path.join(HERE,"data","citizen_service_requests.csv"),index=False)
os.makedirs(os.path.join(HERE,"generator_truth"),exist_ok=True)
pd.DataFrame({"request_id":df["request_id"].values,"citizen_id":cit}).to_csv(os.path.join(HERE,"generator_truth","request_citizen_truth.csv.gz"),index=False)
pd.DataFrame({"office_id":range(n_off),"old_code":old_code,"new_code":new_code,"renamed":renamed}).to_csv(os.path.join(HERE,"generator_truth","office_crosswalk_truth.csv"),index=False)
print(df.shape, df["sla_breached"].mean())
print(df.head(3).T)
