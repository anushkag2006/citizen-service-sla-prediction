"""Rebuild the report (.docx), deck (.pptx), README, model card and project description
from the executed notebook (outputs/metrics.json + notebook printouts), so no number is typed by hand.

Run from the repository root after the notebook has been executed:
    python build/build_deliverables.py
The Word and PowerPoint files are edited in place (their layout is the template)."""
import json, re, math, io
import nbformat, pandas as pd
from docx import Document
from pptx import Presentation
from PIL import Image

M = json.load(open("outputs/metrics.json"))
NB = nbformat.read("Citizen_Service_SLA_Model.ipynb", 4)
OUT = "\n".join(o.get("text", "") for c in NB.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.get("output_type") == "stream")

def grab(pattern, cast=float, group=1):
    m = re.search(pattern, OUT)
    assert m, pattern
    return cast(m.group(group))

# ---- numbers ---------------------------------------------------------------------------
mt = {r["model"]: r for r in M["model_table"]}
G, L, R, B = (mt["Gradient boosting (tuned)"], mt["Logistic regression"], mt["Random forest"], mt["Baseline (service rate)"])
S = M["success"]; LK = M["linkage"]
n_tr, br_tr, n_va, br_va, n_te, br_te = [float(x) for x in re.search(
    r"'train': \((\d+), np\.float64\(([\d.]+)\)\), 'val': \((\d+), np\.float64\(([\d.]+)\)\), 'test': \((\d+), np\.float64\(([\d.]+)\)\)", OUT).groups()]
n_feat = grab(r"(\d+) features:", int)
sw_raw, sw_adj = grab(r"South West gap raw ([\d.]+) ->"), grab(r"-> adjusted ([\d.]+)")
brier_raw, brier_adj = grab(r"Brier: raw ([\d.]+) ->"), grab(r"district-adjusted ([\d.]+)")
d = pd.read_csv("data/citizen_service_requests.csv", usecols=["request_id", "submitted_at", "office_code", "service_type", "birth_year", "docs_uploaded", "staff_on_duty", "id_last4"])
miss = d.isna().mean()
n_codes, n_svc = d.office_code.nunique(), d.service_type.nunique()
wc = M["wrong_case"]; wrec = {r["feature"]: r for r in wc["top"]}
wdate = pd.Timestamp(d.loc[d.request_id == wc["request_id"], "submitted_at"].iloc[0])
fair = M["fairness"]["region"]; rec_hi = max(fair, key=lambda r: r["recall"]); rec_lo = min(fair, key=lambda r: r["recall"])
other_gap = max(abs(r["breach_rate"] - r["mean_pred"]) for g in ["channel", "priority", "age_band"] for r in M["fairness"][g])
other_gap_txt = "%.1f" % (math.ceil(other_gap * 200) / 2)   # round up to nearest 0.5 point
svc = {x["service_type"]: x for x in M["services_top"]}
top4 = sorted(sorted(M["services_top"], key=lambda x: -x["breach_rate"])[:4], key=lambda x: M["services_top"].index(x))
saving = 1 - M["cost_model"] / M["cost_none"]
whatif = 1 - M["staff_whatif"]["after"] / M["staff_whatif"]["before"]
docs_inc, docs_ok = M["docs_effect"]
dow_name = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"][int(wrec["dow"]["value"])]
SW = M["sw_gap"]
rec_op = M["test_recall"]; prec_op = M["test_precision"]
pct = lambda x, n=0: f"{100*x:.{n}f}%"
svc_txt = lambda x: f"{x['service_type']} ({pct(x['breach_rate'],1)})"
EXPL = (f"the model saw an office with an excellent record ({pct(wrec['office_te']['value'])} historical breach rate, {wrec['office_te']['shap']:+.2f}), "
        f"a simple service ({pct(wrec['service_te']['value'])} historical breach rate, {wrec['service_te']['shap']:+.2f}) and a lightly loaded office "
        f"({wrec['req_per_staff']['value']:.1f} requests per staff member, {wrec['req_per_staff']['shap']:+.2f}), against only weak warning signs "
        f"(a {dow_name} submission, {wrec['dow']['shap']:+.2f}, and just {wrec['docs_uploaded']['value']:.0f} documents uploaded, {wrec['docs_uploaded']['shap']:+.2f}).")

# ================================================================== REPORT (.docx)
doc = Document("deliverables/Citizen_Service_Predictive_Analytics_Report.docx")
P = doc.paragraphs

def set_plain(p, text):
    for r in p.runs[1:]: r._r.getparent().remove(r._r)
    p.runs[0].text = text

def set_lab(p, body):            # keep the bold label run, replace the rest
    for r in p.runs[2:]: r._r.getparent().remove(r._r)
    p.runs[1].text = " " + body

def chk(i, starts):
    assert P[i].text.startswith(starts), (i, P[i].text[:60])

chk(5, "Result."); set_lab(P[5], f"The tuned gradient boosting model reaches recall {G['test_recall_p50']:.2f} at a precision of at least 50% on the test period (PR-AUC {G['test_pr_auc']:.2f}, ROC-AUC {G['test_roc_auc']:.2f}). At the chosen threshold it flags {pct(M['flagged_share'],1)} of requests; about half of the flags are real breaches ({pct(prec_op)}) and about a third of all breaches are caught ({pct(rec_op)}).")
chk(6, "Success criteria."); set_lab(P[6], f"Against the naive baseline the model wins by {pct(S['pr_auc_improvement'])} on PR-AUC and {pct(S['roc_auc_improvement'],1)} on ROC-AUC (needs 15%); test recall is within {pct(S['val_test_gap'],1)} of validation (needs 5%); the top five drivers make business sense. Against logistic regression the gain is far smaller, as the caveat says.")
chk(7, "Honest caveat."); set_lab(P[7], f"Logistic regression is almost as good (recall +{pct(S['vs_logistic_recall'],1)}, PR-AUC +{pct(S['vs_logistic_pr_auc'],1)} for gradient boosting), so if logistic regression is taken as the baseline the 15% target is not met. The signal is moderate and the data is simulated, so real-world performance is unknown.")
chk(8, "Actions."); set_lab(P[8], f"Adding three staff to the ten most overloaded offices could cut their expected breaches by about {pct(whatif)}; incomplete documents raise the breach rate from {pct(docs_ok)} to {pct(docs_inc)}.")
chk(11, "The same citizen"); set_plain(P[11], "The same citizen appears under several mobile numbers. The intake form also records the full date of birth and the last four digits of an ID, which makes linking possible.")
chk(14, "Missing values"); set_plain(P[14], f"Missing values in staff on duty ({pct(miss['staff_on_duty'])}), birth year and date of birth ({pct(miss['birth_year'])}), documents uploaded ({pct(miss['docs_uploaded'])}) and ID last four digits ({pct(miss['id_last4'])}).")
chk(16, "780,361"); set_plain(P[16], f"{M['rows_labelled']:,} requests have a known outcome; the overall breach rate is {pct(M['breach_rate'],1)}. Because the data is simulated, every result describes the simulation and must be re-validated on real operational data.")
chk(21, "Linking citizens"); set_plain(P[21], f"Citizens were linked instead of using the mobile number as an identity. Name plus birth year cannot identify a person (only about 300 distinct names for roughly 480,000 people), so the full date of birth and the masked ID (last four digits) from the intake form were added: two mobile numbers that appear with the same name, date of birth and ID belong to one citizen, and chains of such matches are joined (connected components). The {LK['mobiles']:,} mobile numbers become {LK['linked']:,} citizens (the true number in the simulation is {LK['true_people']:,}). Checked against the true citizen IDs saved by the generator, only {LK['mixed']} linked IDs mix different people and {pct(LK['fully_merged'])} of the {LK['multi_number_people']:,} people with several numbers are fully merged. The rest stay split because their ID was blank on the forms where the second number appears. Linking changes the citizen history of {pct(LK['history_changed'])} of requests.")
chk(28, "Three columns"); set_plain(P[28], f"Three columns encode the outcome: closed date, turnaround days and the final status text. Used alone, the status text scores an AUC of {M['leakage_auc_text']:.2f} on the target, so these columns were dropped. Features built from outcomes, such as an office's recent breach rate, use only requests submitted at least 45 days earlier (the longest SLA), whose outcomes are therefore already known, so nothing from the future leaks in.")
chk(33, "36 features" if n_feat == 36 else str(n_feat)); set_plain(P[33], f"{n_feat} features were built, grouped as follows:")
bp = M["best_params"]
chk(43, "Four models"); set_plain(P[43], f"Four models were trained: a naive baseline (the historical breach rate of the service), logistic regression, a random forest and gradient boosting (LightGBM). Time-series cross-validation on the training window compared them, and the gradient boosting model was tuned with a small randomised search scored by the same cross-validation. Best parameters: {bp['num_leaves']} leaves, learning rate {bp['learning_rate']}, {bp['n_estimators']} trees, minimum {bp['min_child_samples']} samples per leaf, {pct(bp['colsample_bytree'])} column sampling, L2 regularisation {bp['reg_lambda']:.0f}.")
chk(47, "Gradient boosting is best"); set_plain(P[47], f"Gradient boosting is best on every measure, but the margin over logistic regression is small (+{pct(S['vs_logistic_recall'],1)} recall, +{pct(S['vs_logistic_pr_auc'],1)} PR-AUC). The relationship is largely additive, so a simple model is a reasonable production choice. The naive baseline almost never reaches 50% precision, which is why its recall at that precision is close to zero and why PR-AUC and ROC-AUC give a fairer comparison.")
chk(56, "Ranking offices"); set_plain(P[56], f"Ranking offices by expected breaches per staff member on the test period identifies the most stretched ones. A what-if analysis adds three staff to the ten worst offices: expected breaches there fall from {M['staff_whatif']['before']:,.0f} to {M['staff_whatif']['after']:,.0f} (about {pct(whatif)} fewer). This is an association-based estimate and should be validated with a pilot.")
chk(60, "A service is"); set_plain(P[60], "A service is a simplification candidate if it has many breaches and a large share is linked to fixable intake problems (incomplete documents, address mismatch, Aadhaar not linked). " + ", ".join(svc_txt(x) for x in top4[:-1]) + f" and {svc_txt(top4[-1])} combine high volume and high breach rates. In the test period, the breach rate is {pct(docs_inc,1)} when documents are flagged as incomplete versus {pct(docs_ok,1)} otherwise, so a document checklist at submission is a cheap first step.")
chk(62, "At a threshold"); set_plain(P[62], f"At a threshold of {M['threshold']:.3f} (set on validation data to give precision of at least 50%), the model flags {pct(M['flagged_share'],1)} of test requests with {pct(prec_op,1)} precision and {pct(rec_op,1)} recall. Under the assumed costs, total expected cost falls from {M['cost_none']:,} units (do nothing) and {M['cost_base']:,} (a simple service-rate rule) to {M['cost_model']:,}, a saving of about {pct(saving)}.")
chk(64, "Calibration is good"); set_plain(P[64], f"Calibration is good overall (expected calibration error {M['ece'][0]:.3f}) and predicted rates match actual rates for channels, priority groups and age bands (within about {other_gap_txt} points). By district there is one clear weakness: the South West district deteriorates from March 2026, a shock the model never saw in training. Actual breach rate there is {pct(SW['actual'],1)} against a predicted {pct(SW['pred'],1)}, an under-prediction of {100*(SW['actual']-SW['pred']):.1f} percentage points.")
chk(67, "Isotonic"); set_plain(P[67], f"Isotonic recalibration of the whole model did not help (ECE rose from {M['ece'][0]:.3f} to {M['ece'][1]:.3f}), so it was not adopted. A lightweight district-level offset, fitted on the first month of the test period (outcomes that had already matured) and applied to the rest, halves the South West gap ({100*sw_raw:.1f} to {100*sw_adj:.1f} points) and slightly improves the Brier score ({brier_raw:.4f} to {brier_adj:.4f}). Recall also differs by district (from {pct(rec_lo['recall'])} in {rec_lo['group']} to {pct(rec_hi['recall'])} in {rec_hi['group']}), largely because base rates differ and, for South West, because of the drift. Subgroup error rates should be monitored monthly and the model retrained regularly.")
chk(70, "Note:"); set_plain(P[70], f"Note: the 15% target is met against the naive baseline, but not against logistic regression (recall +{pct(S['vs_logistic_recall'],1)}, PR-AUC +{pct(S['vs_logistic_pr_auc'],1)}). A simple model is therefore a sensible production choice.")
chk(72, "Request"); set_plain(P[72], f"Request {wc['request_id']} was a {wc['service']} with a {wc['sla']}-day SLA submitted on {wdate.day} {wdate.strftime('%B %Y')}. The model gave it a breach probability of {pct(wc['p'],1)} (threshold {pct(M['threshold'],1)}), so it was not flagged, but it took {wc['took']:.0f} days and breached.")
chk(75, "Why it was wrong"); set_plain(P[75], f"Why it was wrong: {EXPL} Nothing in the data pointed to risk. The delay came from something not recorded, such as an officer on leave or a missed field visit; the simulation includes random delay that no feature can explain, so some misses of this kind are expected. What to do: add features that capture such delays (officer leave, field-visit scheduling) and review services where the model is most often wrong.")
chk(78, "Moderate signal."); set_lab(P[78], f"ROC-AUC is about {G['test_roc_auc']:.2f} and about two thirds of breaches ({pct(1-rec_op)}) are not flagged at the chosen threshold.")
chk(79, "Citizen identity."); set_lab(P[79], f"Linking relies on the ID field: about {pct(1-LK['fully_merged'])} of people with several numbers stay split because their ID was blank, and name plus birth year alone is unsafe. With real data, capture a stable ID token.")

# tables
T0, T1, T2 = doc.tables
def cells(t, rows):
    for r, vals in enumerate(rows):
        for c, v in enumerate(vals):
            cell = t.rows[r].cells[c]; p = cell.paragraphs[0]
            if p.runs:
                for run in p.runs[1:]: run._r.getparent().remove(run._r)
                p.runs[0].text = v
            else: p.add_run(v)
cells(T0, [["Period", "Dates", "Requests", "Breach rate"],
           ["Train", "2025-01-01 to 2025-11-15", f"{int(n_tr):,}", pct(br_tr, 1)],
           ["Embargo", "2025-11-16 to 2025-12-31 (46 days)", "(unused)", "-"],
           ["Validation", "2026-01-01 to 2026-02-15", f"{int(n_va):,}", pct(br_va, 1)],
           ["Embargo", "2026-02-16 to 2026-02-28", "(unused)", "-"],
           ["Test", "2026-03-01 to 2026-05-15", f"{int(n_te):,}", pct(br_te, 1)]])
cells(T1, [["Model", "Val recall@P50", "Test recall@P50", "Test PR-AUC", "Test ROC-AUC"]] +
      [[n, f"{r['val_recall_p50']:.3f}", f"{r['test_recall_p50']:.3f}", f"{r['test_pr_auc']:.3f}", f"{r['test_roc_auc']:.3f}"]
       for n, r in [("Baseline (service rate)", B), ("Logistic regression", L), ("Random forest", R), ("Gradient boosting (tuned)", G)]])
cells(T2, [["Criterion", "Result", "Status"],
           ["Beats the baseline by at least 15% on the agreed metric",
            f"Naive baseline: recall@P50 {G['test_recall_p50']:.3f} vs {B['test_recall_p50']:.3f} (not informative: baseline rarely reaches 50% precision); PR-AUC +{pct(S['pr_auc_improvement'],1)}, ROC-AUC +{pct(S['roc_auc_improvement'],1)}. Logistic regression as baseline: recall +{pct(S['vs_logistic_recall'],1)}, PR-AUC +{pct(S['vs_logistic_pr_auc'],1)}.",
            "Pass vs naive baseline; not met vs logistic"],
           ["Test within 5% of validation", f"Recall gap {pct(S['val_test_gap'],1)}, PR-AUC gap {pct(S['pr_auc_gap'],1)}", "Pass"],
           ["Top five drivers make business sense", "Office history, service complexity, channel, documents uploaded, requests per staff member", "Pass"]])

# figures (same order as in the document)
def swap_picture(part_holder_part, rid, path):
    img = open(path, "rb").read(); part_holder_part.related_parts[rid]._blob = img
    return Image.open(io.BytesIO(img)).size
figs = ["eda_overview", "model_comparison", "shap_summary", "pdp_top5", "office_priorities", "fairness_district", "wrong_prediction"]
for shp, name in zip(doc.inline_shapes, figs):
    rid = shp._inline.graphic.graphicData.pic.blipFill.blip.embed
    w, h = swap_picture(doc.part, rid, f"outputs/{name}.png")
    shp.height = int(shp.width * h / w)
doc.save("deliverables/Citizen_Service_Predictive_Analytics_Report.docx")

# ================================================================== DECK (.pptx)
prs = Presentation("deliverables/Citizen_Service_Findings_Deck.pptx")
def run(sl, sh, p, r, text):
    shape = prs.slides[sl - 1].shapes[sh]
    shape.text_frame.paragraphs[p].runs[r].text = text
def cell(sl, sh, r, c, text):
    prs.slides[sl - 1].shapes[sh].table.rows[r].cells[c].text_frame.paragraphs[0].runs[0].text = text

run(1, 5, 0, 0, f"{G['test_recall_p50']:.2f}")
run(1, 8, 0, 0, f"{G['test_pr_auc']:.2f}"); run(1, 9, 0, 0, f"PR-AUC; naive baseline {B['test_pr_auc']:.2f} (+{pct(S['pr_auc_improvement'])})")
run(1, 11, 0, 0, pct(S["val_test_gap"], 1)); run(1, 14, 0, 0, f"-{pct(saving)}")
run(2, 3, 0, 1, f"Names alone cannot identify people (only 300 distinct names). We linked mobile numbers through name + date of birth + masked ID: {LK['mobiles']:,} numbers became {LK['linked']:,} citizens, {pct(LK['fully_merged'])} of multi-number people merged, {LK['mixed']} wrong merges.")
run(2, 4, 1, 1, "train to mid Nov 2025, validation Jan to mid Feb 2026, test Mar to mid May 2026, with gaps longer than the longest SLA so no outcome crosses a boundary.")
run(2, 4, 0, 1, f"{M['rows_total']:,} requests, Jan 2025 to Jun 2026, {pct(M['breach_rate'],1)} breach rate.")
run(2, 4, 2, 0, f"{n_feat} features: ")
cell(3, 4, 1, 1, f"{B['test_recall_p50']:.3f}"); cell(3, 4, 1, 2, f"{B['test_pr_auc']:.3f}")
for r, row in [(2, L), (3, R), (4, G)]: cell(3, 4, r, 1, f"{row['test_recall_p50']:.3f}"); cell(3, 4, r, 2, f"{row['test_pr_auc']:.3f}")
run(3, 5, 0, 0, f"Metric: recall at precision of at least 50%, because staff can only review a limited number of flags and each must be right about half the time. Test recall is within {pct(S['val_test_gap'],1)} of validation.")
run(3, 6, 0, 0, f"Gain over logistic regression is small (+{pct(S['vs_logistic_recall'],1)} recall, +{pct(S['vs_logistic_pr_auc'],1)} PR-AUC). A simple model is a sensible production choice.")
run(4, 4, 2, 1, f"lowers risk; incomplete documents raise the breach rate from {pct(docs_ok)} to {pct(docs_inc)}.")
run(5, 4, 0, 1, f"+3 staff in the 10 offices with the most expected breaches per staff member cuts their expected breaches from {M['staff_whatif']['before']:,.0f} to {M['staff_whatif']['after']:,.0f} (about {pct(whatif)}). Validate with a pilot.")
byn = {x["service_type"]: x for x in M["services_top"]}
order = sorted(top4, key=lambda x: -x["breach_rate"])
def short(x):
    return f"{x['service_type']} ({pct(x['breach_rate'])} breach)" if x is order[0] else f"{x['service_type'].replace(' Certificate', '')} ({pct(x['breach_rate'])})"
run(5, 4, 1, 1, ", ".join(short(x) for x in order[:-1]) + f" and {short(order[-1])}. Start with a document checklist at submission.")
run(5, 4, 2, 1, f"at threshold {M['threshold']:.3f} the model flags {pct(M['flagged_share'],1)} of requests, {pct(prec_op)} of them real breaches. Assumed cost falls from {M['cost_none']:,} to {M['cost_model']:,} units.")
run(6, 4, 0, 1, f"breach rate is {pct(SW['actual'],1)} against {pct(SW['pred'],1)} predicted: the model under-predicts by {100*(SW['actual']-SW['pred']):.1f} points after a shock from March 2026.")
run(6, 4, 1, 1, f"a district-level calibration offset halves the gap ({100*sw_raw:.1f} to {100*sw_adj:.1f} points). Whole-model recalibration did not help.")
run(6, 4, 2, 1, f"channels, priority groups and age bands are within about {other_gap_txt} points.")
run(6, 5, 0, 0, f"Recall differs by district ({pct(rec_lo['recall'])} in {rec_lo['group']} to {pct(rec_hi['recall'])} in {rec_hi['group']}), mostly because base rates differ. Monitor by district each month.")
run(7, 2, 0, 0, f"A missed breach: why the model said {pct(wc['p'])} and the request took {wc['took']:.0f} days instead of {wc['sla']}")
run(7, 4, 0, 1, f"a {wc['service']} ({wc['sla']}-day SLA) submitted {wdate.day} {wdate.strftime('%B %Y')}, predicted probability {pct(wc['p'],1)}, not flagged.")
run(7, 4, 1, 1, f"an office with an excellent record and a simple service pushed risk down; the only warnings were small ({dow_name} submission, {wrec['docs_uploaded']['value']:.0f} documents).")
run(8, 2, 0, 0, "Success criteria are met against the naive baseline; real data and a pilot come next")
cell(8, 3, 1, 1, f"vs naive baseline: PR-AUC +{pct(S['pr_auc_improvement'])}, ROC-AUC +{pct(S['roc_auc_improvement'],1)}; vs logistic only +{pct(S['vs_logistic_pr_auc'],1)} PR-AUC")
cell(8, 3, 1, 2, "Pass (naive baseline)")
cell(8, 3, 2, 1, f"Recall gap {pct(S['val_test_gap'],1)}")
run(8, 4, 0, 1, f"simulated data, moderate signal (ROC-AUC {G['test_roc_auc']:.2f}), 5:1 cost ratio is an assumption, about {pct(1-LK['fully_merged'])} of multi-number citizens stay unlinked.")
pics = {3: "model_comparison", 4: "shap_summary", 5: "office_priorities", 6: "fairness_district", 7: "wrong_prediction"}
for sl, name in pics.items():
    shp = [s for s in prs.slides[sl - 1].shapes if s.shape_type == 13][0]
    rid = shp._element.blipFill.blip.rEmbed
    img = open(f"outputs/{name}.png", "rb").read()
    prs.slides[sl - 1].part.related_part(rid)._blob = img
    w, h = Image.open(io.BytesIO(img)).size
    shp.height = int(shp.width * h / w)
prs.save("deliverables/Citizen_Service_Findings_Deck.pptx")

# ================================================================== TEXT FILES
drivers = ", ".join(["office history", "service complexity", "channel", "documents uploaded", "requests per staff member"])
open("MODEL_CARD.md", "w").write(f"""# Model card: SLA-breach predictor for citizen service requests

## Summary
Gradient-boosted classifier (LightGBM) that estimates the probability that a service request will close after its SLA deadline, using only information known when the request is submitted.

## Intended use
Rank newly submitted requests so supervisors can pre-empt likely breaches (chase missing documents, rebalance staff). It is a prioritisation aid for human reviewers. It must **not** be used to deny, delay or de-prioritise any citizen's service, and it makes no judgement about individuals.

## Data
* Simulated Delhi e-governance log, {M['rows_total']:,} rows, 2025-01-01 to 2026-06-30 (see `generate_data.py`). {M['rows_labelled']:,} rows have a known outcome; breach rate {pct(M['breach_rate'],1)}.
* Not real citizen data. Quirks reproduced from the brief: multiple mobile numbers per citizen, mid-year office re-coding ({n_codes} codes map to 120 offices), free-text remarks, missing values.
* Citizens are linked across mobile numbers through name + date of birth + masked ID: {LK['mobiles']:,} numbers become {LK['linked']:,} citizens (truth {LK['true_people']:,}); {pct(LK['fully_merged'])} of multi-number people are fully merged and {LK['mixed']} linked IDs wrongly mix people.
* Leakage removed: `closed_at`, `turnaround_days` and `final_status_text` (AUC {M['leakage_auc_text']:.2f} on their own) are dropped. Outcome-based features (office/district breach history) use only requests submitted at least 45 days earlier, the longest SLA.

## Training and evaluation
* Time-aware split with embargo gaps: train 2025-01-01..2025-11-15 ({int(n_tr):,}), validation 2026-01-01..2026-02-15 ({int(n_va):,}), test 2026-03-01..2026-05-15 ({int(n_te):,}).
* {n_feat} features: office workload and staffing ratios, rolling arrival counts, citizen history, lagged breach rates, train-only target encodings, calendar fields, normalised intake remarks.
* Models: naive baseline, logistic regression, random forest, LightGBM (tuned by randomised search with time-series cross-validation).
* Agreed metric: **recall at precision >= 50%**, because staff can review only a limited number of flags and each flag must be right about half the time.

## Performance (test)
Recall@P50 {G['test_recall_p50']:.3f}, PR-AUC {G['test_pr_auc']:.3f}, ROC-AUC {G['test_roc_auc']:.3f}. Validation-to-test gap {pct(S['val_test_gap'],1)} (recall) and {pct(S['pr_auc_gap'],1)} (PR-AUC). Calibration error (ECE) {M['ece'][0]:.3f}.
Operating point: threshold {M['threshold']:.3f} flags {pct(M['flagged_share'],1)} of requests, precision {pct(prec_op,1)}, recall {pct(rec_op,1)}.

## Explanations
SHAP and partial dependence show risk rising with office breach history, service complexity, requests per staff member and incomplete documents, and falling with more uploaded documents. These match operational common sense.

## Limitations and risks
* **Synthetic data.** Performance on real Delhi data is unknown; retrain and re-validate before any use.
* **Modest signal.** ROC-AUC is about {G['test_roc_auc']:.2f} and about two thirds of breaches are not flagged at the chosen threshold. Logistic regression is almost as accurate (gradient boosting is only +{pct(S['vs_logistic_recall'],1)} recall, +{pct(S['vs_logistic_pr_auc'],1)} PR-AUC better), so a simpler model may be preferable in production. The 15% improvement target is met against the naive baseline, not against logistic regression.
* **Citizen identity.** Linking depends on the ID field; about {pct(1-LK['fully_merged'])} of people with several numbers stay split because their ID was blank. With real data, use a stable ID token.
* **Drift.** The South West district deteriorates from March 2026 and the model under-predicts it by {100*(SW['actual']-SW['pred']):.1f} percentage points (after a district offset: {100*sw_adj:.1f}). Monitor calibration by district monthly and retrain regularly.
* **Cost assumptions.** The 5:1 cost ratio for missed breaches versus false alarms is an assumption to confirm with the department.
* **Fairness.** Error rates differ by district (recall ranges from {pct(rec_lo['recall'])} in {rec_lo['group']} to {pct(rec_hi['recall'])} in {rec_hi['group']}), mostly reflecting different base rates and the South West drift. Check subgroup performance before deployment.
* Associations, not causes: the staffing what-if (+3 staff in the 10 busiest offices, -{pct(whatif,1)} expected breaches) should be validated with a pilot.
""")

open("deliverables/PROJECT_DESCRIPTION.txt", "w").write(
f"I built a model that predicts, at the moment a citizen-service request is submitted, whether it will breach its service-level agreement (SLA), so a Delhi e-governance department can act early. The brief describes a fictional mission and provides no data, so I simulated about {M['rows_total']//1000},000 requests (January 2025 to June 2026) containing the problems the brief lists: one citizen under several mobile numbers, office codes renamed mid-year, free-text remarks, missing values and columns that reveal the outcome. I cleaned the data by linking mobile numbers into citizens through name, date of birth and masked ID ({LK['mobiles']:,} numbers became {LK['linked']:,} citizens, checked against the simulation's truth), rebuilding office history through a code crosswalk ({n_codes} codes map to 120 offices) and turning the free text into flags. I removed three leaking columns, which scored {M['leakage_auc_text']:.2f} AUC on their own, and used outcome-based features only from requests at least 45 days old. I split by date with gaps longer than the longest SLA, engineered {n_feat} features (workload per staff member, rolling arrivals, citizen history, lagged breach rates, calendar and remark flags) and compared a baseline, logistic regression, a random forest and a tuned gradient boosting model using time-series cross-validation. The business metric is recall at precision of at least 50%, because staff can only review a limited number of flags. On the test period the tuned model reaches recall {G['test_recall_p50']:.2f}, PR-AUC {G['test_pr_auc']:.2f} and ROC-AUC {G['test_roc_auc']:.2f}, beating the naive baseline by {pct(S['pr_auc_improvement'])} on PR-AUC, and its validation-to-test gap is {pct(S['val_test_gap'],1)}. Logistic regression is almost as good, which I report honestly. SHAP and partial dependence show that office history, service complexity, channel, uploaded documents and requests per staff member drive risk. The results translate into actions: adding staff to the ten busiest offices could cut their expected breaches by about {pct(whatif)}, and incomplete documents raise breach rates from {pct(docs_ok)} to {pct(docs_inc)}. A fairness check found one drifting district, South West, which the model under-predicts, and a calibration offset halves that gap. I also explain one wrong prediction in detail. Limitations: the data is synthetic, so real-world performance is unknown.\n")

readme = open("README.md").read()
a = readme.index("## Headline results")
head = f"""## Headline results (test period 2026-03-01 to 2026-05-15, {int(n_te):,} requests)
| Model | Recall @ precision >= 50% | PR-AUC | ROC-AUC |
|---|---|---|---|
| Baseline (service breach rate) | {B['test_recall_p50']:.3f} | {B['test_pr_auc']:.3f} | {B['test_roc_auc']:.3f} |
| Logistic regression | {L['test_recall_p50']:.3f} | {L['test_pr_auc']:.3f} | {L['test_roc_auc']:.3f} |
| Random forest | {R['test_recall_p50']:.3f} | {R['test_pr_auc']:.3f} | {R['test_roc_auc']:.3f} |
| **Gradient boosting (tuned)** | **{G['test_recall_p50']:.3f}** | **{G['test_pr_auc']:.3f}** | **{G['test_roc_auc']:.3f}** |

* Gradient boosting beats the naive baseline by +{pct(S['pr_auc_improvement'])} PR-AUC and +{pct(S['roc_auc_improvement'],1)} ROC-AUC. Against logistic regression the gain is small (+{pct(S['vs_logistic_recall'],1)} recall, +{pct(S['vs_logistic_pr_auc'],1)} PR-AUC), so the 15% target is met against the naive baseline but not against logistic regression, and a simple model is nearly as good.
* Test vs validation recall gap: {pct(S['val_test_gap'],1)} (limit 5%).
* Citizen linking: {LK['mobiles']:,} mobile numbers become {LK['linked']:,} citizens (truth {LK['true_people']:,}); {pct(LK['fully_merged'])} of multi-number people fully merged, {LK['mixed']} wrong merges.
* Top drivers: office history, service complexity, channel, documents uploaded, requests per staff member.
* At the chosen threshold the model flags {pct(M['flagged_share'],1)} of requests with {pct(prec_op)} precision and {pct(rec_op)} recall; under assumed costs (missed breach = 5, false alarm = 1) that cuts expected cost by {pct(saving)} versus doing nothing.
* Known weakness: the South West district drifts upward from March 2026 and the model under-predicts it by {100*(SW['actual']-SW['pred']):.1f} points; a district-level calibration offset roughly halves the gap.
"""
readme = readme[:a] + head
readme = readme.replace("| `build/` | Source used to build the notebook |", "| `build/` | `nb_source.py` (notebook source) and `build_deliverables.py` (rebuilds the report, deck, README, model card and description from the executed notebook) |")
readme = readme.replace("Gradient boosting beats", "Gradient boosting beats")
open("README.md", "w").write(readme)
print("built: report, deck, MODEL_CARD, PROJECT_DESCRIPTION, README")
