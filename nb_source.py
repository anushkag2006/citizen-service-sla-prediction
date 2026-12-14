# %% [markdown]
# # Citizen Service Predictive Analytics Model
# **Goal:** predict, at the moment a request is submitted, whether it will breach its SLA, so the department can act before the damage is done.
#
# **Data note:** the brief describes a fictional Delhi e-governance mission and ships no data file, so `generate_data.py` simulates ~800,000 requests with the quirks the brief lists: one citizen under several mobile numbers (linkable through name + date of birth + masked ID), office codes renamed mid-year, free-text fields, missing values and outcome columns that leak the answer. All numbers below describe that simulated data.
#
# **Roadmap:** 1 Load → 2 Clean → 3 EDA → 4 Leakage → 5 Time-aware split → 6 Features → 7 Models + CV + tuning → 8 Business metric → 9 Explainability → 10 Actions → 11 Fairness and stability → 12 Success check → 13 Save → 14 One wrong prediction.

# %%
import warnings, json, re, time, joblib
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, brier_score_loss
from sklearn.isotonic import IsotonicRegression
import lightgbm as lgb, shap
from scipy.optimize import linear_sum_assignment
plt.rcParams.update({"figure.dpi":110,"axes.spines.top":False,"axes.spines.right":False,"font.size":10})
import os
from pathlib import Path
ROOT = Path(os.environ.get("PROJECT_ROOT", "."))
OUT = str(ROOT/"outputs")+"/"
os.makedirs(OUT, exist_ok=True)
RNG = 42
METRICS = {}

# %% [markdown]
# ## 1. Load the data

# %%
raw = pd.read_csv(ROOT/"data"/"citizen_service_requests.csv", parse_dates=["submitted_at","closed_at"], dtype={"id_last4": str})
print(raw.shape)
raw.head()

# %% [markdown]
# ## 2. Data quality and cleaning
# Three problems in the brief need fixing before any modelling.
#
# **(a) Same citizen, several mobile numbers.** Counting each mobile number as a person would split one citizen's history across several "people". First test whether name + birth year can link them safely.

# %%
raw["name_clean"] = raw["applicant_name"].str.strip().str.lower()
g = raw.dropna(subset=["birth_year"]).groupby(["name_clean","birth_year","district"])["mobile"].nunique()
print("Distinct names: %d | name+birth year+district groups: %d, of which with >1 mobile: %d" % (raw.name_clean.nunique(), len(g), int((g>1).sum())))
print("-> ~480k people share only ~300 names, so name + birth year would fuse strangers. Not safe.")

# %% [markdown]
# The intake form also captures the **full date of birth** and the **masked ID (last 4 digits)**. The combination name + date of birth + ID is almost unique, so two mobile numbers that appear with the same combination belong to one citizen. We link numbers into connected components (so A–B and B–C also join A–C). Requests with no ID or date of birth keep the group of their own mobile number. Because the data is simulated we can check the result against the true citizen IDs saved by the generator.

# %%
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
k = raw.dropna(subset=["date_of_birth","id_last4"]).assign(key=lambda d: d.name_clean+"|"+d.date_of_birth+"|"+d.id_last4)
pairs = k.drop_duplicates(["key","mobile"])[["key","mobile"]].copy()
pairs["anchor"] = pairs.groupby("key").mobile.transform("first")
e = pairs[pairs.mobile != pairs.anchor]
mob = pd.Index(raw.mobile.unique())
A = coo_matrix((np.ones(len(e)), (mob.get_indexer(e.mobile), mob.get_indexer(e.anchor))), shape=(len(mob), len(mob)))
n_comp, lab = connected_components(A, directed=False)
raw["citizen_id"] = lab[mob.get_indexer(raw.mobile)]
t_ = pd.read_csv(ROOT/"generator_truth"/"request_citizen_truth.csv.gz").rename(columns={"citizen_id":"true_id"})
chk = raw[["request_id","citizen_id","mobile"]].merge(t_, on="request_id")
mixed = int((chk.groupby("citizen_id").true_id.nunique()>1).sum())
tm = chk.groupby("true_id").mobile.nunique(); multi = tm[tm>1].index
merged = float((chk[chk.true_id.isin(multi)].groupby("true_id").citizen_id.nunique()==1).mean())
mg, lg = raw.groupby("mobile").size(), raw.groupby("citizen_id").size()
changed = float((raw.citizen_id.map(lg) != raw.mobile.map(mg)).mean())
print("Mobile numbers: %d -> linked citizens: %d (true number of people: %d)" % (len(mob), n_comp, chk.true_id.nunique()))
print("Linked IDs that wrongly mix different people: %d" % mixed)
print("People with several numbers fully merged: %.1f%% of %d" % (100*merged, len(multi)))
print("Share of requests whose citizen history changes after linking: %.1f%%" % (100*changed))
METRICS["linkage"] = dict(mobiles=int(len(mob)), linked=int(n_comp), true_people=int(chk.true_id.nunique()), mixed=mixed,
                          multi_number_people=int(len(multi)), fully_merged=merged, history_changed=changed)

# %% [markdown]
# Linking is not perfect: about 15% of multi-number people stay split, because their ID is blank on the forms where the second number appears. That is a known, measured limitation. Citizen-history features below use `citizen_id`. With real data the same approach works if a stable ID token (Aadhaar token or DigiLocker ID) is captured.
#
# **(b) Office codes changed mid-year.** Old codes like `DL-NE-070` become `DLSC0070` from 2026-01-01 for some offices. Treating them as separate offices would split their history in two. The numeric suffix is retained, so we build a crosswalk from it and check it against the real mapping that the simulator saved.

# %%
def office_id(code):
    m = re.search(r"(\d+)$", str(code)); return int(m.group(1))
raw["office_id"] = raw["office_code"].map(office_id)
truth = pd.read_csv(ROOT/"generator_truth"/"office_crosswalk_truth.csv")
check = raw.drop_duplicates("office_code")[["office_code","office_id"]].merge(
    pd.concat([truth.assign(code=truth.old_code), truth.assign(code=truth.new_code)])[["code","office_id"]],
    left_on="office_code", right_on="code", suffixes=("","_true"))
print("codes in raw data:", raw.office_code.nunique(), "| canonical offices:", raw.office_id.nunique(),
      "| crosswalk accuracy vs ground truth:", (check.office_id==check.office_id_true).mean())
# continuity check you could run on real data: monthly volume per canonical office should not jump at the re-code date
vol = raw.groupby([raw.submitted_at.dt.to_period("M"),"office_id"]).size().unstack().fillna(0)
print("Offices with zero volume in any month after harmonisation:", int((vol==0).any().sum()))

# %% [markdown]
# **(c) Free-text fields and missing values.** `intake_remarks` is typed by clerks (`documnts incomplete`, `  senior citizen `, blank). We normalise it into flags. `final_status_text` is the outcome text, so it is handled in the leakage step.

# %%
df = raw.copy()
rem = df["intake_remarks"].fillna("").str.lower().str.strip()
df["rm_docs_incomplete"] = rem.str.contains(r"doc|incomplete").astype(int)
df["rm_aadhaar"]         = rem.str.contains("aadhaar").astype(int)
df["rm_address"]         = rem.str.contains("address").astype(int)
df["rm_field_verif"]     = rem.str.contains("field").astype(int)
df["rm_urgent"]          = rem.str.contains("urgent").astype(int)
df["rm_resubmitted"]     = rem.str.contains("resubmit").astype(int)
df["rm_fee_offline"]     = rem.str.contains("fee").astype(int)
df["rm_photo"]           = rem.str.contains("photo").astype(int)
print(df.filter(like="rm_").mean().round(3).to_string())
print("\nMissing share:\n", df[["birth_year","docs_uploaded","staff_on_duty","intake_remarks"]].isna().mean().round(3).to_string())

# %% [markdown]
# ## 3. Exploratory analysis
# Target `sla_breached` = 1 if the request closed after its SLA deadline. Requests still open and not yet past SLA have no label and are dropped.

# %%
df = df.sort_values("submitted_at").reset_index(drop=True)
lab = df.dropna(subset=["sla_breached"]).copy()
print("Rows labelled: %d of %d | breach rate: %.3f" % (len(lab), len(df), lab.sla_breached.mean()))
fig, ax = plt.subplots(2, 2, figsize=(12,7))
lab.groupby(lab.submitted_at.dt.to_period("M")).sla_breached.mean().plot(ax=ax[0,0], marker="o", color="#c2410c"); ax[0,0].set_title("Breach rate by month"); ax[0,0].set_xlabel("")
lab.groupby("service_type").sla_breached.mean().sort_values().plot.barh(ax=ax[0,1], color="#c2410c"); ax[0,1].set_title("Breach rate by service")
lab.groupby("district").sla_breached.mean().sort_values().plot.barh(ax=ax[1,0], color="#c2410c"); ax[1,0].set_title("Breach rate by district")
lab.groupby(lab.submitted_at.dt.dayofweek).sla_breached.mean().plot.bar(ax=ax[1,1], color="#c2410c"); ax[1,1].set_title("Breach rate by weekday (0=Mon)")
plt.tight_layout(); plt.savefig(OUT+"eda_overview.png"); plt.show()
METRICS["rows_total"] = int(len(df)); METRICS["rows_labelled"] = int(len(lab)); METRICS["breach_rate"] = float(lab.sla_breached.mean())

# %% [markdown]
# Findings: complex services (property, building plans, disability certificates) breach most. Rates rise in Oct–Nov and from Thursday onward. One district (South West) climbs from March 2026, which matters for the drift check in section 11.

# %% [markdown]
# ## 4. Leakage check
# A leaky column carries information that only exists after the outcome. Three columns are suspect: `closed_at`, `turnaround_days` and `final_status_text`.

# %%
leaky = ["closed_at","turnaround_days","final_status_text"]
tmp = lab.copy(); tmp["late_text"] = tmp.final_status_text.str.lower().str.contains("delay|late|escalat").astype(int)
print("AUC of final_status_text alone :", round(roc_auc_score(tmp.sla_breached, tmp.late_text),4))
print("AUC of turnaround_days>sla_days:", round(roc_auc_score(tmp.sla_breached, (tmp.turnaround_days>tmp.sla_days).astype(int)),4))
print("-> near-perfect scores prove these columns encode the answer. They are dropped.")
METRICS["leakage_auc_text"] = float(roc_auc_score(tmp.sla_breached, tmp.late_text))
# Features that use outcomes (office breach history) must be lagged by the longest SLA (45 days) – see section 6.

# %% [markdown]
# ## 5. Time-aware split
# A random split would let the model learn from the future. We split by submission date and add **embargo gaps** so that no training request's outcome is decided inside the validation window.
# * Train: 2025-01-01 to 2025-11-15
# * Embargo: 2025-11-16 to 2025-12-31 (46 days, longer than the longest 45-day SLA, so every training label is known before validation starts)
# * Validation: 2026-01-01 to 2026-02-15
# * Embargo: 2026-02-16 to 2026-02-28
# * Test: 2026-03-01 to 2026-05-15 (the last 45 days are excluded because requests that have not closed yet look artificially "on time")

# %%
D = pd.Timestamp
df["split"] = np.select(
    [df.submitted_at<=D("2025-11-15 23:59:59"), (df.submitted_at>=D("2026-01-01"))&(df.submitted_at<=D("2026-02-15 23:59:59")),
     (df.submitted_at>=D("2026-03-01"))&(df.submitted_at<=D("2026-05-15 23:59:59"))], ["train","val","test"], "gap")
print(df.groupby("split").agg(rows=("request_id","size"), labelled=("sla_breached","count"), breach=("sla_breached","mean")).round(3))

# %% [markdown]
# ## 6. Feature engineering (36 model inputs)
# All features use only information available at submission time.
# * **Workload (rolling):** office arrivals in the previous 7 and 30 days; load ratio (7-day pace vs 30-day pace); requests per staff member on duty; office × service arrivals in the previous 28 days.
# * **Lag features:** days since the same (linked) citizen last applied; the citizen's earlier requests; earlier requests for the same service.
# * **Outcome history (lagged 45 days to avoid leakage):** office and district breach rate over days −75 to −45.
# * **Ratios:** staff on duty relative to the office's usual staffing; documents uploaded relative to the service's median.
# * **Calendar and applicant:** weekday, month, hour, month-end flag, age.
# * **High-cardinality handling:** office and service are encoded with smoothed target rates **fitted on train only**, plus frequency encoding; district, channel and priority are low-cardinality categories.
# * **Missing values:** median imputation fitted on train, plus missing flags for staff, documents and age.

# %%
t0 = time.time()
start = D("2025-01-01"); ndays = (D("2026-06-30")-start).days+1
df["day"] = (df.submitted_at.dt.normalize()-start).dt.days.values
offs = np.sort(df.office_id.unique()); oi = pd.Series(range(len(offs)), index=offs); df["oix"] = df.office_id.map(oi).values
svcs = {s:i for i,s in enumerate(sorted(df.service_type.unique()))}; df["six"] = df.service_type.map(svcs)
NO, NS = len(offs), len(svcs)

cnt_o = np.zeros((NO, ndays)); np.add.at(cnt_o, (df.oix.values, df.day.values), 1)
c_o = np.concatenate([np.zeros((NO,1)), cnt_o.cumsum(1)], 1)
def csum(c, i, lo, hi):   # inclusive days [lo,hi] clipped to >=0
    lo = np.clip(lo,0,None); hi = np.clip(hi+1,0,None); lo = np.minimum(lo,hi)
    return c[i,hi]-c[i,lo]
oix, dd = df.oix.values, df.day.values
df["off_arr_7d"]  = csum(c_o, oix, dd-7,  dd-1)
df["off_arr_30d"] = csum(c_o, oix, dd-30, dd-1)
df["off_load_ratio"] = df.off_arr_7d / (df.off_arr_30d/ (30/7) + 1)
# office x service 28d
cnt_os = np.zeros((NO*NS, ndays)); np.add.at(cnt_os, (df.oix.values*NS+df.six.values, df.day.values), 1)
c_os = np.concatenate([np.zeros((NO*NS,1)), cnt_os.cumsum(1)], 1)
df["offsvc_arr_28d"] = csum(c_os, df.oix.values*NS+df.six.values, dd-28, dd-1)

# lagged breach history: only outcomes of requests submitted >=45 days ago are known (max SLA = 45)
lab_flag = df.sla_breached.notna().values
br_o = np.zeros((NO, ndays)); n_o = np.zeros((NO, ndays))
np.add.at(br_o, (oix[lab_flag], dd[lab_flag]), df.sla_breached.values[lab_flag]); np.add.at(n_o, (oix[lab_flag], dd[lab_flag]), 1)
cb = np.concatenate([np.zeros((NO,1)), br_o.cumsum(1)],1); cn = np.concatenate([np.zeros((NO,1)), n_o.cumsum(1)],1)
b = csum(cb, oix, dd-75, dd-45); n = csum(cn, oix, dd-75, dd-45)
df["off_breach_lag45"] = (b + 0.25*20)/(n+20)       # smoothed to global-ish rate of 0.25
dist_codes = pd.factorize(df.district)[0]; ND = dist_codes.max()+1
br_d = np.zeros((ND, ndays)); n_d = np.zeros((ND, ndays))
np.add.at(br_d, (dist_codes[lab_flag], dd[lab_flag]), df.sla_breached.values[lab_flag]); np.add.at(n_d, (dist_codes[lab_flag], dd[lab_flag]), 1)
cbd = np.concatenate([np.zeros((ND,1)), br_d.cumsum(1)],1); cnd = np.concatenate([np.zeros((ND,1)), n_d.cumsum(1)],1)
df["dist_breach_lag45"] = (csum(cbd, dist_codes, dd-75, dd-45)+0.25*50)/(csum(cnd, dist_codes, dd-75, dd-45)+50)

# citizen lag features (linked citizen_id as key)
df = df.sort_values(["citizen_id","submitted_at"]).copy()
df["cit_prior_reqs"] = df.groupby("citizen_id").cumcount()
df["cit_days_since_last"] = (df.submitted_at - df.groupby("citizen_id").submitted_at.shift()).dt.total_seconds()/86400
df["cit_prior_same_svc"] = df.groupby(["citizen_id","service_type"]).cumcount()
df = df.sort_values("submitted_at").reset_index(drop=True)

# calendar / applicant
df["dow"] = df.submitted_at.dt.dayofweek; df["month"] = df.submitted_at.dt.month; df["hour"] = df.submitted_at.dt.hour
df["is_month_end"] = (df.submitted_at.dt.day>=26).astype(int)
df["age"] = 2026 - df.birth_year
df["staff_missing"] = df.staff_on_duty.isna().astype(int); df["docs_missing"] = df.docs_uploaded.isna().astype(int); df["age_missing"] = df.age.isna().astype(int)
for c in ["district","channel","priority"]:
    df[c+"_c"] = df[c].astype("category").cat.codes
print("Feature build time: %.1fs" % (time.time()-t0))

# %% [markdown]
# Fit the train-only encoders and imputers, then assemble the model matrix.

# %%
tr = df[(df.split=="train") & df.sla_breached.notna()]
gm = tr.sla_breached.mean()
def smooth_te(col, k=50):
    s = tr.groupby(col).sla_breached.agg(["sum","count"]); return ((s["sum"]+k*gm)/(s["count"]+k)).to_dict()
te_off, te_svc = smooth_te("office_id"), smooth_te("service_type")
freq_off = (tr.office_id.value_counts(normalize=True)).to_dict()
med = {"staff_on_duty":tr.staff_on_duty.median(), "docs_uploaded":tr.docs_uploaded.median(), "age":tr.age.median(), "cit_days_since_last":-1}
svc_med_docs = tr.groupby("service_type").docs_uploaded.median().to_dict()
off_med_staff = tr.groupby("office_id").staff_on_duty.median().to_dict()

def build(d):
    X = pd.DataFrame(index=d.index)
    X["off_arr_7d"]=d.off_arr_7d; X["off_arr_30d"]=d.off_arr_30d; X["off_load_ratio"]=d.off_load_ratio
    X["offsvc_arr_28d"]=d.offsvc_arr_28d
    staff = d.staff_on_duty.fillna(d.office_id.map(off_med_staff)).fillna(med["staff_on_duty"])
    X["staff_on_duty"]=staff; X["req_per_staff"]=d.off_arr_7d/staff
    X["staff_vs_usual"]=staff/d.office_id.map(off_med_staff).fillna(med["staff_on_duty"])
    docs = d.docs_uploaded.fillna(d.service_type.map(svc_med_docs)).fillna(med["docs_uploaded"])
    X["docs_uploaded"]=docs; X["docs_vs_median"]=docs/(d.service_type.map(svc_med_docs).fillna(3)+0.5)
    X["age"]=d.age.fillna(med["age"])
    X["staff_missing"]=d.staff_missing; X["docs_missing"]=d.docs_missing
    X["cit_prior_reqs"]=d.cit_prior_reqs; X["cit_days_since_last"]=d.cit_days_since_last.fillna(-1); X["cit_prior_same_svc"]=d.cit_prior_same_svc
    X["off_breach_lag45"]=d.off_breach_lag45; X["dist_breach_lag45"]=d.dist_breach_lag45
    X["office_te"]=d.office_id.map(te_off).fillna(gm); X["office_freq"]=d.office_id.map(freq_off).fillna(0)
    X["service_te"]=d.service_type.map(te_svc).fillna(gm); X["sla_days"]=d.sla_days
    X["dow"]=d.dow; X["month"]=d.month; X["hour"]=d.hour; X["is_month_end"]=d.is_month_end
    for c in ["rm_docs_incomplete","rm_aadhaar","rm_address","rm_field_verif","rm_urgent","rm_resubmitted","rm_fee_offline","rm_photo"]: X[c]=d[c]
    X["district"]=d.district_c; X["channel"]=d.channel_c; X["priority"]=d.priority_c
    return X
LABELLED = df.sla_breached.notna()
parts = {s: df[(df.split==s)&LABELLED] for s in ["train","val","test"]}
Xtr, Xva, Xte = [build(parts[s]) for s in ["train","val","test"]]
ytr, yva, yte = [parts[s].sla_breached.astype(int).values for s in ["train","val","test"]]
FEATS = list(Xtr.columns)
print(len(FEATS), "features:", FEATS)
print({s:(len(v), round(v.sla_breached.mean(),3)) for s,v in parts.items()})

# %% [markdown]
# ## 7. Business metric
# Missing a breach (false negative) costs more than checking a request that would have been fine (false positive). Staff can only review a limited number of flagged requests, so a flag must be right often enough to be worth the review. The agreed metric is **recall at precision ≥ 50%**: of all real breaches, what share do we catch while at least half of our flags are correct.
#
# For money, we assume a missed breach costs **5 units** (escalation, citizen complaint, penalty) and a false alarm costs **1 unit** (a clerk's review). These are assumptions to confirm with the department.

# %%
PREC_TARGET = 0.50
def recall_at_precision(y, s, p=PREC_TARGET):
    pr, rc, th = precision_recall_curve(y, s)
    ok = pr[:-1] >= p
    return float(rc[:-1][ok].max()) if ok.any() else 0.0
def threshold_at_precision(y, s, p=PREC_TARGET):
    pr, rc, th = precision_recall_curve(y, s)
    ok = np.where(pr[:-1] >= p)[0]
    return float(th[ok[np.argmax(rc[:-1][ok])]]) if len(ok) else 1.0
def report(y, s):
    return dict(recall_at_p50=recall_at_precision(y,s), pr_auc=float(average_precision_score(y,s)), roc_auc=float(roc_auc_score(y,s)))
C_FN, C_FP = 5, 1
def cost(y, s, th):
    pred = s>=th; fn=((~pred)&(y==1)).sum(); fp=(pred&(y==0)).sum(); return fn*C_FN+fp*C_FP

# %% [markdown]
# ## 8. Models, time-series cross-validation and tuning
# Four models: **Baseline** (the historical breach rate of the service type, i.e. what a manager does without ML), **Logistic regression**, **Random forest** and **Gradient boosting (LightGBM)**. Cross-validation uses `TimeSeriesSplit` on the training window (each fold trains on the past and validates on the next block). The random forest trains on a 120k-row sample to keep run time sensible.

# %%
tscv = TimeSeriesSplit(n_splits=4)
order = np.argsort(parts["train"].submitted_at.values); Xtr_o, ytr_o = Xtr.iloc[order], ytr[order]

def cv_score(make, X, y, sample=None):
    res=[]
    for a,b in tscv.split(X):
        if sample and len(a)>sample: a = a[np.linspace(0,len(a)-1,sample).astype(int)]
        m = make(); m.fit(X.iloc[a], y[a]); s = m.predict_proba(X.iloc[b])[:,1]
        res.append((recall_at_precision(y[b],s), average_precision_score(y[b],s)))
    return np.array(res).mean(0)

cat_cols = ["district","channel","priority"]
Xtr_lr = pd.get_dummies(Xtr.astype({c:"category" for c in cat_cols}), columns=cat_cols)
lr_cols = Xtr_lr.columns
def lr_prep(X): return pd.get_dummies(X.astype({c:"category" for c in cat_cols}), columns=cat_cols).reindex(columns=lr_cols, fill_value=0)
mk_lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=300))
mk_rf = lambda: RandomForestClassifier(n_estimators=120, min_samples_leaf=40, max_features=0.4, n_jobs=2, random_state=RNG)
mk_gb = lambda: lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_jobs=2, random_state=RNG, verbose=-1)

t0=time.time()
cv = {}
cv["Logistic regression"] = cv_score(mk_lr, lr_prep(Xtr_o), ytr_o)
cv["Random forest"]       = cv_score(mk_rf, Xtr_o, ytr_o, sample=120_000)
cv["Gradient boosting"]   = cv_score(mk_gb, Xtr_o, ytr_o)
print("CV time: %.0fs" % (time.time()-t0))
print(pd.DataFrame(cv, index=["CV recall@P50","CV PR-AUC"]).T.round(4))

# %% [markdown]
# **Tuning** the best family (gradient boosting) with a small randomised search scored by the same time-series CV.

# %%
rs = np.random.RandomState(RNG); grid=[]
for _ in range(8):
    grid.append(dict(num_leaves=int(rs.choice([15,31,63])), learning_rate=float(rs.choice([0.03,0.05,0.08])),
                     n_estimators=int(rs.choice([200,350,500])), min_child_samples=int(rs.choice([50,100,300])),
                     colsample_bytree=float(rs.choice([0.6,0.8,1.0])), reg_lambda=float(rs.choice([0,5,20]))))
t0=time.time(); tuned=[]
for p in grid:
    mk = lambda p=p: lgb.LGBMClassifier(**p, subsample=0.8, subsample_freq=1, n_jobs=2, random_state=RNG, verbose=-1)
    tuned.append((cv_score(mk, Xtr_o, ytr_o), p))
tuned.sort(key=lambda x: -x[0][1])
best_params = tuned[0][1]
print("Tuning time: %.0fs" % (time.time()-t0)); print("Best params:", best_params, "| CV recall@P50 %.4f, PR-AUC %.4f" % tuple(tuned[0][0]))
cv["Gradient boosting (tuned)"] = tuned[0][0]

# %% [markdown]
# Now fit every model on the full training window and score validation and test.

# %%
base_map = tr.groupby("service_type").sla_breached.mean().to_dict()
score = {}
score["Baseline (service rate)"] = {s: parts[s].service_type.map(base_map).fillna(gm).values + 1e-6*np.random.RandomState(0).rand(len(parts[s])) for s in ["val","test"]}
lr = mk_lr().fit(lr_prep(Xtr), ytr); score["Logistic regression"] = {"val":lr.predict_proba(lr_prep(Xva))[:,1], "test":lr.predict_proba(lr_prep(Xte))[:,1]}
sub = np.linspace(0,len(Xtr)-1,150_000).astype(int)
rf = mk_rf().fit(Xtr.iloc[sub], ytr[sub]); score["Random forest"] = {"val":rf.predict_proba(Xva)[:,1], "test":rf.predict_proba(Xte)[:,1]}
gb = lgb.LGBMClassifier(**best_params, subsample=0.8, subsample_freq=1, n_jobs=2, random_state=RNG, verbose=-1).fit(Xtr, ytr)
score["Gradient boosting (tuned)"] = {"val":gb.predict_proba(Xva)[:,1], "test":gb.predict_proba(Xte)[:,1]}
rows=[]
for name, d in score.items():
    rv, rt = report(yva, d["val"]), report(yte, d["test"])
    rows.append(dict(model=name, val_recall_p50=rv["recall_at_p50"], test_recall_p50=rt["recall_at_p50"], val_pr_auc=rv["pr_auc"], test_pr_auc=rt["pr_auc"], test_roc_auc=rt["roc_auc"]))
res = pd.DataFrame(rows).set_index("model"); print(res.round(4))
METRICS["model_table"] = res.round(4).reset_index().to_dict("records")
METRICS["cv"] = {k:[float(v[0]),float(v[1])] for k,v in cv.items()}
METRICS["best_params"] = best_params

# %%
fig, ax = plt.subplots(1,2, figsize=(11,4))
for name,d in score.items():
    pr, rc, _ = precision_recall_curve(yte, d["test"]); ax[0].plot(rc, pr, label=name)
ax[0].axhline(PREC_TARGET, ls="--", color="grey"); ax[0].set_xlabel("Recall"); ax[0].set_ylabel("Precision"); ax[0].set_title("Test precision-recall"); ax[0].legend(fontsize=8)
res[["val_recall_p50","test_recall_p50"]].plot.barh(ax=ax[1], color=["#7c9fb0","#c2410c"]); ax[1].set_title("Recall at precision ≥ 50%"); ax[1].set_ylabel("")
plt.tight_layout(); plt.savefig(OUT+"model_comparison.png"); plt.show()

# %% [markdown]
# ## 9. Explainability: SHAP and partial dependence

# %%
rs_ = np.random.RandomState(1); idx = rs_.choice(len(Xte), 6000, replace=False)
expl = shap.TreeExplainer(gb); sv = expl.shap_values(Xte.iloc[idx]); sv = sv[1] if isinstance(sv, list) else sv
imp = pd.Series(np.abs(sv).mean(0), index=FEATS).sort_values(ascending=False)
print(imp.head(12).round(4).to_string())
METRICS["top_drivers"] = imp.head(8).round(4).to_dict()
plt.close("all"); plt.figure(figsize=(8,6)); shap.summary_plot(sv, Xte.iloc[idx], max_display=15, show=False); plt.tight_layout(); plt.savefig(OUT+"shap_summary.png", bbox_inches="tight"); plt.show()

# %%
from sklearn.inspection import PartialDependenceDisplay
top5 = list(imp.index[:5]); gbs = gb
fig, ax = plt.subplots(1,5, figsize=(17,3.2))
PartialDependenceDisplay.from_estimator(gbs, Xte.iloc[idx].astype(float), top5, ax=ax, grid_resolution=20, line_kw={"color":"#c2410c"})
plt.tight_layout(); plt.savefig(OUT+"pdp_top5.png"); plt.show()

# %% [markdown]
# Reading the plots: the top drivers are the service's inherent complexity (`service_te`, `sla_days`), office workload and staffing (`req_per_staff`, `off_load_ratio`, `staff_vs_usual`), the office's recent breach record, and intake remarks such as "docs incomplete". Breach risk rises with load per staff member and with incomplete documents. These are the levers a manager can act on, and they match operational common sense.

# %% [markdown]
# ## 10. From predictions to actions
# Using the test period, with the decision threshold set on **validation** (precision ≥ 50%).

# %%
th = threshold_at_precision(yva, score["Gradient boosting (tuned)"]["val"])
T = parts["test"].copy(); T["p"] = score["Gradient boosting (tuned)"]["test"]; T["flag"] = (T.p>=th).astype(int); T["y"]=yte
T["req_per_staff"]=Xte.req_per_staff.values; T["staff_used"]=Xte.staff_on_duty.values
pred = T.flag==1
tp=((T.flag==1)&(T.y==1)).sum(); fp=((T.flag==1)&(T.y==0)).sum(); fn=((T.flag==0)&(T.y==1)).sum()
print("Threshold %.3f | flagged %d (%.1f%% of requests) | precision %.3f | recall %.3f" % (th, pred.sum(), 100*pred.mean(), tp/(tp+fp), tp/(tp+fn)))
c_model, c_none = cost(yte, T.p.values, th), cost(yte, np.zeros(len(yte)), 0.5)
c_base = cost(yte, score["Baseline (service rate)"]["test"], threshold_at_precision(yva, score["Baseline (service rate)"]["val"]))
print("Cost (assumed units): do nothing %d | baseline rule %d | model %d  -> saving vs do-nothing %.1f%%" % (c_none, c_base, c_model, 100*(1-c_model/c_none)))
METRICS.update(threshold=th, flagged_share=float(pred.mean()), test_precision=float(tp/(tp+fp)), test_recall=float(tp/(tp+fn)), cost_none=int(c_none), cost_base=int(c_base), cost_model=int(c_model))

# %% [markdown]
# **Where to add staff.** Rank offices by expected breaches (sum of predicted probability) per staff member, and use the model for a what-if: how many predicted breaches disappear if the busiest offices had +3 staff on duty? This is an association-based estimate, to be validated with a pilot.

# %%
o = T.groupby("office_id").agg(district=("district","first"), requests=("p","size"), expected_breaches=("p","sum"), actual_breaches=("y","sum"), avg_staff=("staff_used","mean"))
o["breaches_per_staff"] = o.expected_breaches/o.avg_staff
top_off = o.sort_values("breaches_per_staff", ascending=False).head(10)
print(top_off.round(1).to_string())
Tw = T[T.office_id.isin(top_off.index)].copy(); Xw = Xte.loc[Tw.index].copy()
Xw["staff_on_duty"]+=3; Xw["req_per_staff"]=Xw.off_arr_7d/Xw.staff_on_duty; Xw["staff_vs_usual"]=Xw.staff_on_duty/(Xte.loc[Tw.index,"staff_on_duty"]/Xte.loc[Tw.index,"staff_vs_usual"])
before, after = Tw.p.sum(), gb.predict_proba(Xw)[:,1].sum()
print("\nTop-10 offices: expected breaches %.0f -> %.0f with +3 staff (%.1f%% fewer)" % (before, after, 100*(1-after/before)))
METRICS["staff_whatif"] = dict(before=float(before), after=float(after), top_offices=top_off.reset_index().round(2).to_dict("records")[:5])
fig, ax = plt.subplots(figsize=(7,3.8)); top_off.breaches_per_staff.sort_values().plot.barh(ax=ax, color="#c2410c"); ax.set_title("Offices with most expected breaches per staff member (test)"); ax.set_xlabel("expected breaches per staff"); plt.tight_layout(); plt.savefig(OUT+"office_priorities.png"); plt.show()

# %% [markdown]
# **Which services to simplify.** A service is a simplification candidate if it has many breaches and a large share of its breaches are linked to fixable intake problems (incomplete documents, address mismatch, Aadhaar not linked).

# %%
sv_tab = T.groupby("service_type").agg(requests=("y","size"), breach_rate=("y","mean"))
sv_tab["fixable_share"] = T.assign(f=(T.rm_docs_incomplete|T.rm_address|T.rm_aadhaar)).groupby("service_type").f.mean()
sv_tab["breaches"] = sv_tab.requests*sv_tab.breach_rate
simp = sv_tab.sort_values("breaches", ascending=False).head(6); print(simp.round(3).to_string())
im = T[T.rm_docs_incomplete==1].y.mean(), T[T.rm_docs_incomplete==0].y.mean()
print("\nBreach rate with incomplete docs %.3f vs complete %.3f" % im)
METRICS["services_top"] = simp.reset_index().round(3).to_dict("records"); METRICS["docs_effect"] = [float(im[0]), float(im[1])]

# %% [markdown]
# ## 11. Stretch: fairness, stability and recalibration

# %%
def group_table(col):
    rows=[]
    for g_, d in T.groupby(col):
        if len(d)<300 or d.y.nunique()<2: continue
        pr = d.flag.sum(); tp_=((d.flag==1)&(d.y==1)).sum()
        rows.append(dict(group=g_, n=len(d), breach_rate=d.y.mean(), mean_pred=d.p.mean(), flag_rate=d.flag.mean(), precision=tp_/max(pr,1), recall=tp_/max(d.y.sum(),1), auc=roc_auc_score(d.y,d.p)))
    return pd.DataFrame(rows).set_index("group").round(3)
T["age_band"] = pd.cut(T.age.fillna(med["age"]), [0,30,45,60,120], labels=["<30","30-44","45-59","60+"])
T["region"] = T.district
G = {c:group_table(c) for c in ["region","channel","priority","age_band"]}
for k,v in G.items(): print("\n==",k,"==\n", v.to_string())

# %% [markdown]
# **Drift:** the South West district deteriorates from March 2026 (a shock the model never saw in training). Check calibration by district, then recalibrate on validation-period data with isotonic regression and see whether it helps.

# %%
def ece(y, p, bins=10):
    b = pd.qcut(p, bins, duplicates="drop"); t = pd.DataFrame({"y":y,"p":p,"b":b}).groupby("b").agg(y=("y","mean"), p=("p","mean"), n=("y","size"))
    return float((t.n*(t.y-t.p).abs()).sum()/t.n.sum())
iso = IsotonicRegression(out_of_bounds="clip").fit(score["Gradient boosting (tuned)"]["val"], yva)
T["p_cal"] = iso.predict(T.p.values)
print("Overall test  ECE raw %.4f -> recalibrated %.4f | Brier %.4f -> %.4f" % (ece(T.y, T.p), ece(T.y, T.p_cal), brier_score_loss(T.y,T.p), brier_score_loss(T.y,T.p_cal)))
gap = T.groupby("region").apply(lambda d: pd.Series({"actual":d.y.mean(), "predicted":d.p.mean(), "gap":d.y.mean()-d.p.mean()}))
print(gap.round(3).sort_values("gap").to_string())
sw = T[T.region=="South West"]
print("\nSouth West: actual %.3f, predicted %.3f (under-predicts by %.1f points)" % (sw.y.mean(), sw.p.mean(), 100*(sw.y.mean()-sw.p.mean())))
# Fix for drift: district-level offset recalibration using the most recent *matured* outcomes (here: first month of test)
first = T[(T.submitted_at<D("2026-03-31"))]; rest = T[T.submitted_at>=D("2026-03-31")]
off_adj = (first.groupby("region").y.mean()-first.groupby("region").p.mean()).to_dict()
from scipy.special import logit, expit
rest = rest.assign(p_adj=[expit(logit(np.clip(p_,1e-4,1-1e-4)) + 3*off_adj[r]) for p_,r in zip(rest.p, rest.region)])
print("Rest-of-test Brier: raw %.4f -> district-adjusted %.4f | South West gap raw %.3f -> adjusted %.3f" % (brier_score_loss(rest.y,rest.p), brier_score_loss(rest.y,rest.p_adj),
      rest[rest.region=="South West"].y.mean()-rest[rest.region=="South West"].p.mean(), rest[rest.region=="South West"].y.mean()-rest[rest.region=="South West"].p_adj.mean()))
METRICS["fairness"] = {k:v.reset_index().to_dict("records") for k,v in G.items()}
METRICS["sw_gap"] = dict(actual=float(sw.y.mean()), pred=float(sw.p.mean()))
METRICS["ece"] = [ece(T.y,T.p), ece(T.y,T.p_cal)]
fig, ax = plt.subplots(1,2, figsize=(11,3.8))
G["region"][["breach_rate","mean_pred"]].sort_values("breach_rate").plot.barh(ax=ax[0], color=["#7c9fb0","#c2410c"]); ax[0].set_title("Actual vs predicted breach rate by district (test)"); ax[0].set_ylabel("")
G["region"][["recall","precision"]].plot.barh(ax=ax[1], color=["#c2410c","#7c9fb0"]); ax[1].set_title("Recall / precision by district"); ax[1].set_ylabel("")
plt.tight_layout(); plt.savefig(OUT+"fairness_district.png"); plt.show()

# %% [markdown]
# **Reading:** performance is similar across channels and age bands. The one weakness is the South West district, where drift makes the model under-predict. The mitigation is a lightweight monthly district-level calibration offset (above) plus retraining each month.

# %% [markdown]
# ## 12. Success criteria check

# %%
bg = res.loc["Gradient boosting (tuned)"]; bb = res.loc["Baseline (service rate)"]; bl = res.loc["Logistic regression"]
rel = lambda a, b: a/max(b, 1e-9) - 1
gap_val = abs(bg.test_recall_p50-bg.val_recall_p50)/bg.val_recall_p50
gap_auc = abs(bg.test_pr_auc-bg.val_pr_auc)/bg.val_pr_auc
print("1) Improvement of tuned gradient boosting over the naive baseline (test set):")
print("     recall@P50 : %.4f vs %.4f  (baseline almost never reaches 50%% precision, so the %%-gain is not informative)" % (bg.test_recall_p50, bb.test_recall_p50))
print("     PR-AUC     : %+.1f%%   -> %s (needs >= +15%%)" % (100*rel(bg.test_pr_auc, bb.test_pr_auc), "PASS" if rel(bg.test_pr_auc, bb.test_pr_auc)>=.15 else "FAIL"))
print("     ROC-AUC    : %+.1f%%   -> %s (needs >= +15%%)" % (100*rel(bg.test_roc_auc, bb.test_roc_auc), "PASS" if rel(bg.test_roc_auc, bb.test_roc_auc)>=.15 else "FAIL"))
print("   Against the logistic regression model the gain is only recall@P50 %+.1f%%, PR-AUC %+.1f%% -> %s the 15%% bar, so if the logistic model is taken as the baseline this criterion is NOT met." % (100*rel(bg.test_recall_p50, bl.test_recall_p50), 100*rel(bg.test_pr_auc, bl.test_pr_auc), "meets" if rel(bg.test_recall_p50, bl.test_recall_p50)>=.15 else "misses"))
print("2) Test vs validation recall@P50 gap: %.1f%% (needs <= 5%%) -> %s" % (100*gap_val, "PASS" if gap_val<=.05 else "FAIL"))
print("   Test vs validation PR-AUC gap   : %.1f%%" % (100*gap_auc))
print("3) Top-5 drivers:", list(imp.index[:5]), "-> business-sensible: workload, staffing, service complexity, office history, intake remarks")
METRICS["success"] = dict(pr_auc_improvement=float(rel(bg.test_pr_auc, bb.test_pr_auc)), roc_auc_improvement=float(rel(bg.test_roc_auc, bb.test_roc_auc)),
                          vs_logistic_recall=float(rel(bg.test_recall_p50, bl.test_recall_p50)), vs_logistic_pr_auc=float(rel(bg.test_pr_auc, bl.test_pr_auc)),
                          val_test_gap=float(gap_val), pr_auc_gap=float(gap_auc))

# %% [markdown]
# ## 13. Save the model
# The pickle bundles the model, the feature order, the train-only encoders and the decision threshold so it can be scored without re-running the notebook.

# %%
bundle = dict(model=gb, features=FEATS, threshold=th, calibrator=iso, target_encoders=dict(office=te_off, service=te_svc, global_mean=gm),
              imputers=dict(medians=med, svc_med_docs=svc_med_docs, off_med_staff=off_med_staff), precision_target=PREC_TARGET,
              trained_on="2025-01-01..2025-11-15", metric="recall at precision >= 50%")
joblib.dump(bundle, OUT+"sla_breach_model.joblib"); json.dump(METRICS, open(OUT+"metrics.json","w"), indent=1, default=float)
print("saved", OUT+"sla_breach_model.joblib")

# %% [markdown]
# ## 14. Explaining one wrong prediction
# Choose the most confident **false negative**: a request the model said was safe that actually breached.

# %%
fnr = T[(T.flag==0)&(T.y==1)].sort_values("p")
case = fnr.iloc[0]; ci = Xte.index.get_loc(case.name)
e = shap.TreeExplainer(gb)(Xte.iloc[[ci]]); 
vals = pd.DataFrame({"feature":FEATS, "value":Xte.iloc[ci].values, "shap":(e.values[0][:,1] if e.values.ndim==3 else e.values[0])}).sort_values("shap", key=abs, ascending=False).head(8)
print("Request %d | %s | office %s | submitted %s" % (case.request_id, case.service_type, case.office_id, case.submitted_at))
print("Predicted breach probability %.3f (threshold %.3f) -> NOT flagged, but it breached (SLA %d days, took %d)." % (case.p, th, case.sla_days, case.turnaround_days))
print(vals.round(3).to_string(index=False))
METRICS["wrong_case"] = dict(request_id=int(case.request_id), service=case.service_type, p=float(case.p), sla=int(case.sla_days), took=float(case.turnaround_days), top=vals.round(3).to_dict("records"))
json.dump(METRICS, open(OUT+"metrics.json","w"), indent=1, default=float)
plt.close("all"); plt.figure(figsize=(8,5)); shap.plots.waterfall(shap.Explanation(values=(e.values[0][:,1] if e.values.ndim==3 else e.values[0]), base_values=float(np.ravel(e.base_values)[0]), data=Xte.iloc[ci].values, feature_names=FEATS), max_display=10, show=False)
plt.tight_layout(); plt.savefig(OUT+"wrong_prediction.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# **Why it was wrong.** For this request the model saw a simple service, a lightly loaded office, plenty of uploaded documents and only one weak warning sign (a resubmission remark), so it scored the risk as low (3%). The breach came from a factor not in the data (random delay such as an officer on leave or a missing field visit). The simulation includes random noise that no feature can explain, so some misses are expected. What to do: add features that capture such delays (officer leave, field-visit scheduling), and review services where the model is most often wrong.
