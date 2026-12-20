"""Generate the eight-page technical report from recorded experiment artifacts."""
from pathlib import Path
import json
import argparse
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak,KeepTogether
from xml.sax.saxutils import escape
from .config import ROOT,DATA,RESULTS

NAVY=colors.HexColor("#183b50")
TEAL=colors.HexColor("#087b79")
MUTED=colors.HexColor("#536b79")
PALE=colors.HexColor("#e9f2f3")
LINE=colors.HexColor("#cddce2")
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name="CoverTitle",fontName="Helvetica-Bold",fontSize=27,leading=31,spaceAfter=12,textColor=NAVY))
styles.add(ParagraphStyle(name="SectionTitle",fontName="Helvetica-Bold",fontSize=20,leading=24,spaceAfter=10,textColor=NAVY))
styles.add(ParagraphStyle(name="Sub",fontName="Helvetica-Bold",fontSize=12,leading=15,spaceBefore=8,spaceAfter=5,textColor=TEAL))
styles.add(ParagraphStyle(name="BodyReport",fontName="Helvetica",fontSize=10,leading=13.6,spaceAfter=7,textColor=colors.HexColor("#1d2934")))
styles.add(ParagraphStyle(name="SmallReport",fontName="Helvetica",fontSize=8.4,leading=10.4,spaceAfter=4,textColor=MUTED))
styles.add(ParagraphStyle(name="Cell",fontName="Helvetica",fontSize=8.3,leading=10.4,textColor=NAVY))
styles.add(ParagraphStyle(name="HeadCell",fontName="Helvetica-Bold",fontSize=8.3,leading=10.4,textColor=colors.white))

def para(t,style="BodyReport"):
    return Paragraph(t,styles[style])

def tbl(labels,rows,widths=None):
    cells=[[para(escape(str(x)),"HeadCell") for x in labels]]
    cells += [[para(escape(str(x)),"Cell") for x in r] for r in rows]
    table=Table(cells,colWidths=widths,repeatRows=1,hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),NAVY),("VALIGN",(0,0),(-1,-1),"TOP"),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,PALE]),
        ("BOTTOMPADDING",(0,0),(-1,-1),6),("TOPPADDING",(0,0),(-1,-1),6),
        ("LEFTPADDING",(0,0),(-1,-1),6),("RIGHTPADDING",(0,0),(-1,-1),6),
        ("LINEBELOW",(0,-1),(-1,-1),.5,LINE)
    ]))
    return table

def fig(name,width=6.55*inch):
    p=RESULTS/name
    im=Image(str(p)); factor=width/im.imageWidth
    im.drawWidth=width; im.drawHeight=im.imageHeight*factor
    return im

def heading(n,title):
    return [para(f"SECTION {n:02d}","SmallReport"),para(title,"SectionTitle")]

def pct(v): return f"{100*v:.2f}%"
def f(v): return f"{v:.3f}"

def main(student1='Ezziddin Zaben - 12217880', student2='Ahmad Abu Ghdaib - 12217835'):
    audit=json.loads((DATA/"audit.json").read_text())
    dec=json.loads((RESULTS/"decision.json").read_text())
    scratch=json.loads((RESULTS/"scratch_verification.json").read_text())
    validation=pd.read_csv(RESULTS/"validation_metrics.csv")
    final=pd.read_csv(RESULTS/"test_metrics.csv")
    cv=pd.read_csv(RESULTS/"cv_trials.csv")
    features=pd.read_csv(RESULTS/"feature_experiments.csv")
    stress=pd.read_csv(RESULTS/"robustness.csv")
    noise=pd.read_csv(RESULTS/"noisy_label_fit_study.csv")
    errors=pd.read_csv(RESULTS/"error_cases.csv")
    chosen=dec["selected_model"]
    selected=final[final.model==chosen].iloc[0]
    selected_val=validation[validation.model==chosen].iloc[0]
    report=ROOT/"report"/"PhishGuard_Technical_Report.pdf"
    report.parent.mkdir(exist_ok=True)
    doc=SimpleDocTemplate(str(report),pagesize=A4,leftMargin=43,rightMargin=43,topMargin=47,bottomMargin=42,
                          title="PhishGuard ML - Technical Report",author="PhishGuard ML")
    story=[]
    # Page 1
    story += [para("AN-NAJAH NATIONAL UNIVERSITY · COMPUTER ENGINEERING","SmallReport"),
              Spacer(1,11),para("PhishGuard ML","CoverTitle"),
              para("Machine Learning Decision Support System","SectionTitle"),
              para("Technical report | Data Mining &amp; Machine Learning | Semester project","SmallReport"),
              Spacer(1,10),
              tbl(["Student", "Student"], [[student1, student2]], [250,250]), Spacer(1,12),
              para("1. Engineering objective","Sub"),
              para("PhishGuard is an educational system that flags a previously unseen HTTP(S) URL as likely phishing or likely legitimate. It supports a person deciding whether to treat a link as suspicious; it does not automatically block links and cannot establish safety. Only the normalized hostname contributes to the score, and the output is a class plus an uncalibrated model score and a validation-derived decision threshold."),
              para("A false negative (missed phishing URL) may expose a user to fraud; a false positive creates an unnecessary warning. We assume a false-negative cost of 5 units and a false-positive cost of 1 unit as an illustrative engineering choice, not an observed monetary value. The cost is 5 × FN + FP."),
              para("System workflow","Sub"),
              tbl(["Input","Offline feature extraction","Frozen inference","Decision"],
                  [["URL text","44 hostname features, computed offline","Median imputer, scaling and logistic regression","Score ≥ threshold → likely phishing"]],
                  [94,157,133,116]),Spacer(1,12),
              para(f"Summary of the held-out evaluation: <b>{escape(chosen)}</b> was selected using validation cost; on the fixed test set it obtained accuracy <b>{pct(selected.accuracy)}</b>, F1 <b>{f(selected.f1)}</b> and ROC-AUC <b>{f(selected.roc_auc)}</b>. The fixed test split was previously evaluated during development. Section 7 includes a fresh same-source check."),
              para("The revision changes feature extraction, validation policy and testing.","SmallReport"),PageBreak()]
    # Page 2
    story += heading(2,"Data understanding & preparation")
    story += [para("Data source and quality","Sub"),
              para("PhiUSIIL Phishing URL (Website) is a publicly documented UCI dataset by Prasad and Chandra (2024), released under CC BY 4.0. The source contains URLs with extracted website characteristics. We used only raw URL text and source labels, excluded all original derived scores, page-content features, identifiers and metadata, and inverted the source target to 1 = phishing, 0 = legitimate."),
              tbl(["Data audit","Observed"],
                  [["Original records",f"{audit['original_records']:,}"],
                   ["Original legitimate / phishing",f"{audit['source_label_counts']['1']:,} / {audit['source_label_counts']['0']:,}"],
                   ["Missing URL or target / conflicting URLs",f"{audit['missing_url_or_label_rows']} / {audit['conflicting_unique_urls_removed']}"],
                   ["Duplicate URL rows removed",f"{audit['duplicate_url_rows']:,}"],
                   ["Clean source / fixed stratified sample",f"{audit['clean_source_records']:,} / {audit['sample_records']:,}"],
                   ["Unparseable sampled URLs removed",audit["invalid_sample_urls_removed"]],
                   ["Input / constant training feature",f"{audit['features']} inputs; 17 vary / non_ascii_count"]],
                  [275,225]),Spacer(1,8),
              para("Fixed group-aware holdout (seed 42)","Sub"),
              tbl(["Partition","Total","Legitimate","Phishing"],
                  [[p,sum(c.values()),c["0"],c["1"]] for p,c in [("Train",audit["split_counts"]["train"]),("Validation",audit["split_counts"]["validation"]),("Test",audit["split_counts"]["test"])]],
                  [200,100,100,100]),
              para("Five group-stratified folds were created once; two became independent validation and test sets. Hostnames (lowercase, no www. prefix) were hashed and never used as predictors. Zero group overlap was verified. Grouping by hostname is not equivalent to grouping by registered domain; related subdomains may remain."),
              para("Preprocessing and outlier policy","Sub"),
              para("Training had no missing measurements. Median imputation, optional standardization and feature selection are fitted within training folds. IQR fences flag 869 host lengths and 2,525 hyphen counts. Sparse features can have zero IQR, so these flags alone do not justify dropping rows."),
              para("All 8,250 legitimate training URLs used HTTPS and had empty paths. The earlier classifier flagged every legitimate validation link after adding a slash. We removed protocol and page-specific predictors and strip a leading www. The original 16 measurements are supplemented by 20 suffix flags and eight indicators for component structure, character runs and account or service terms. These patterns may be specific to the source. See data/data_dictionary.csv for definitions.","SmallReport"),
              PageBreak()]
    # Page 3
    story += heading(3,"Model implementation & verification")
    story += [para("Six compared classifiers","Sub"),
              para("The baseline is a majority-prior Dummy classifier. The five required classifiers are KNN, Gaussian Naive Bayes, logistic regression, decision tree (Gini) and random forest. Each nonbaseline model was tuned via 3-fold stratified group cross-validation on training data (F1). All transformations are inside each fitted pipeline."),
              tbl(["Model","CV parameters considered","Best parameters"],
                  [["Dummy","Prior strategy","Prior"],["KNN","K: 3, 7, 15, 31","K = 15"],
                   ["Gaussian NB","Variance smoothing: 1e-9, 1e-7, 1e-5","1e-5"],
                   ["Logistic regression","C: 0.01, 0.1, 1, 10","C = 10"],
                   ["Decision tree","Depth: 1, 3, 6, 12, unlimited; min leaf: 1, 8","Depth 12, min leaf 8"],
                   ["Random forest","Trees: 60, 120; depth: 6, 14, unlimited; min leaf 2","120 trees, unlimited, leaf 2"]],
                   [115,252,133]),
              para("KNN from scratch (NumPy)","Sub"),
              para("The implementation stores transformed training vectors and labels. For each query x, it computes squared Euclidean distance to every training point, d²(x,z) = sum of (xi - zi)² over all features i. Sorting selects the K closest training points; each class receives its neighbour-vote fraction. The class with the highest vote wins; a class tie selects the smaller label. Stable row ordering breaks exact distance ties."),
              para("Manual trace: training vectors (0,0):0, (1,0):0, (5,5):1 and (6,5):1; query (0.2,0.1), K=1. Squared distances are 0.05, 0.65, 47.05 and 57.65. The first point is closest, yielding class 0 (likely legitimate)."),
              tbl(["Verification item","Measured result"],
                  [["Identical transformed training / validation subset",f"{scratch['train_records']:,} / {scratch['validation_records']:,}"],
                   ["K; exact label agreement",f"{scratch['k']}; {pct(scratch['label_agreement'])}"],
                   ["Vote-score agreement; mean absolute difference",f"{pct(scratch['probability_agreement'])}; {scratch['score_mae']:.6f}"],
                   ["Scratch / library F1",f"{f(scratch['scratch_f1'])} / {f(scratch['library_f1'])}"],
                   ["Small untied example","Exact predictions match"]],
                  [275,225]),Spacer(1,8),
              para("The scratch implementation is a separate educational algorithm, not a wrapper around scikit-learn KNN. Both versions received the same scaled arrays and labels. All 23 score differences occurred at equal-distance boundaries. Two changed the majority vote. The NumPy version resolves distance ties by training order.","SmallReport"),PageBreak()]
    # Page 4
    story += heading(4,"Controlled experiments")
    story += [para("Scaling and feature selection","Sub"),
              para("For KNN, K=15, the same fixed training and validation rows, median imputation and threshold 0.5 were held constant. Only scaling and feature selection changed. F-score feature selection was fitted on training data."),
              tbl(["Experiment","Precision","Recall","F1","ROC-AUC"],
                  [[r.experiment,f(r.precision),f(r.recall),f(r.f1),f(r.roc_auc)] for _,r in features.iterrows()],
                  [190,76,76,76,82]),
              para("Scaling raised validation F1 from 0.744 to 0.757. Standardizing gave rare flags more influence relative to lengths. Keeping only ten features lowered F1 to 0.691, consistent with loss of complementary signals."),
              para("Underfitting and overfitting","Sub"),
              fig("tree_depth.png",5.9*inch),
              para("Figure 1. A stump underfits (0.641 train, 0.637 CV). With leaf size one, depth 12 reaches 0.733 CV. Unlimited depth increases train F1 to 0.942 while CV declines to 0.707.","SmallReport"),
              fig("noisy_label_fit_study.png",5.9*inch),
              para("Figure 2. Flipping 450 of 3,000 training labels leaves validation clean. From depth 6 to unlimited, noisy training F1 rises from 0.643 to 0.949 while validation F1 falls from 0.735 to 0.610.","SmallReport"),
              PageBreak()]
    # Page 5
    story += heading(5,"Model selection & held-out evaluation")
    story += [para("Validation decisions","Sub"),
              para("For each model we searched validation cutoffs in steps of 0.01 plus an all-negative option. The earlier 16-feature model produced excessive alerts under unconstrained cost minimization. We retained a 10% validation false-positive ceiling as a workload assumption. Among feasible cutoffs we minimize 5 FN + FP, then prefer higher F1 and proximity to 0.5. Dummy uses 0.5."),
              tbl(["Model","CV F1","Validation F1","Threshold","Cost"],
                  [[r.model,f(r.cv_f1),f(r.f1),f(r.threshold),int(r.cost)] for _,r in validation.iterrows()],[143,82,100,88,87]),
              para(f"Frozen model: <b>{escape(chosen)}</b> at threshold <b>{dec['threshold']:.2f}</b>; validation cost {int(selected_val.cost)} (FN={int(selected_val.fn)}, FP={int(selected_val.fp)}). Model score is an uncalibrated class-1 score, not a verified probability."),
              para("Final test results (4,800 previously evaluated records)","Sub"),
              tbl(["Model","Accuracy","Precision","Recall","F1","ROC-AUC","Cost"],
                  [[r.model,pct(r.accuracy),f(r.precision),f(r.recall),f(r.f1),f(r.roc_auc),int(r.cost)] for _,r in final.iterrows()],
                  [127,68,65,61,58,65,56]),
              fig("roc.png",5.9*inch),
              para("Figure 3. ROC curves compare rankings. Logistic regression had the lowest feasible validation cost (3,173 versus 3,271 for the expanded forest). The prior 16-feature forest cost 3,471. The original test split is reused for retrospective comparison.","SmallReport"),
              PageBreak()]
    # Page 6
    story += heading(6,"Decision threshold & error analysis")
    story += [para("Confusion matrices at frozen thresholds","Sub"),
              fig("confusion_matrices.png",6.65*inch),
              para("Figure 4. Rows = actual class, columns = prediction. Labels: 0 = legitimate, 1 = phishing. All five classifiers and Dummy are evaluated at the corresponding validation-derived threshold (Dummy: 0.5).","SmallReport"),
              para(f"Selected model: TN={int(selected.tn)}, FP={int(selected.fp)}, FN={int(selected.fn)}, TP={int(selected.tp)}. Cost = 5 × {int(selected.fn)} + {int(selected.fp)} = <b>{int(selected.cost)}</b>. The test contains {int(selected.fn+selected.fp)} errors; the consequences of missed phishing motivate recall-sensitive decisions."),
              para("Anonymized examples from the error log","Sub"),
              tbl(["Error","Host dots","Host length","Hyphens","Score"],
                  [[r.error_type,int(r.host_dots),int(r.host_length),int(r.host_hyphens),f(r.model_score)] for _,r in errors.groupby("error_type").head(2).iterrows()],[155,85,90,85,85]),
              para("The classifier cannot distinguish a malicious page from a legitimate page on the same hostname. Collapsing www. can also merge different services. The 580 missed phishing cases illustrate the cost of the limited representation and warning budget. Reviewers should treat lower scores as inconclusive."),
              PageBreak()]
    # Page 7
    story += heading(7,"Robustness & limitations")
    story += [para("Frozen model stress tests","Sub"),
              para("Perturbations were applied only to copies of evaluation features; labels, fitted pipeline, model and threshold were held fixed. Missing-value mask used seed 42, with about 10% of cells blanked. Gaussian noise used 0.20 × training IQR per nonbinary feature, clipped nonnegative (ratios also clipped to 1). Long hosts have at least 22 characters (training upper quartile)."),
              tbl(["Scenario","N","Precision","Recall","F1","Cost / record"],
                  [[r.scenario,int(r.n),f(r.precision),f(r.recall),f(r.f1),f(r.cost_per_record)] for _,r in stress.iterrows()],[180,57,65,65,65,68]),
              fig("robustness.png",6.2*inch),
              para("Figure 5. Missing values increased misses from 580 to 629. Noise increased false alarms from 246 to 682. Long hosts form a phishing-heavy subgroup, so its high recall cannot be extrapolated to all links.","SmallReport"),
              para("Engineering limitations","Sub"),
              para("Adding / or /about to all 2,750 legitimate validation links changed zero scores. Each variant produced 258 false alarms. The earlier URL model produced four on original links and 2,750 after adding /. The new rule sacrifices original-sample precision for consistency."), 
              para("On 4,800 previously unused hosts from the same source, accuracy rose from 82.06% to 83.02%, recall from 66.67% to 70.54% and F1 from 0.750 to 0.770. The new model caught 75 more phishing links at the cost of 29 additional false alarms. Other sources and future traffic remain untested. Related subdomains can cross groups."),
              PageBreak()]
    # Page 8
    story += heading(8,"Application & reproducibility")
    if (RESULTS/"app_demo.png").exists():
        story += [fig("app_demo.png",4.6*inch),para("Figure 6. Local Flask interface after submitting a demonstration URL.","SmallReport")]
    else:
        story += [tbl(["Application input","Application response"],
                      [["HTTP(S) URL text","Offline lexical features → model score → predicted class at threshold 0.41."]],
                      [173,327])]
    story += [para("Run and reproduce","Sub"),
              para("Install requirements with Python 3.11/3.12. Run <b>python -m phishguard.prepare</b> to rebuild features from the checksum-verified source (or use bundled features.csv.gz), <b>python -m phishguard.train</b> to regenerate experiments and save the model, <b>python -m phishguard.fit_study</b> for the additional clean/noisy training-depth studies, <b>python -m unittest discover -s tests -v</b> for tests, and <b>python app.py</b> to open the local app at 127.0.0.1:5000."),
              para(f"Reproducibility: seed 42, fixed group partitions, pinned ML dependencies; {len(cv)} CV trials, including {int((~cv.cv_winner).sum())} not selected. Full CV/threshold logs, control experiments, metrics, error cases, data dictionary, source checksum, and trained artifact are included. Run the ten tests to verify the local build."),
              para("Reproducing the hostname checks","Sub"),
              para("Run python -m phishguard.check_hosts after training. The script verifies the source checksum, compares path variants and skips the prior 4,800 evaluation hosts, then scores the next 4,800 distinct unseen hosts in seeded order with both models. Inspect path_check.csv and additional_hosts.csv in results. The summary text describes the recorded run and requires review if the experiment changes."),
              para("References","Sub"),
              para("Prasad, A. &amp; Chandra, S. (2024). PhiUSIIL Phishing URL (Website), UCI Machine Learning Repository, dataset 967, CC BY 4.0. https://archive.ics.uci.edu/dataset/967/phiusil-phishing-url-dataset. Associated paper: https://doi.org/10.1016/j.cose.2023.103545. <br/>Semester Project Brief, Data Mining &amp; Machine Learning, An-Najah National University, Computer Engineering.","SmallReport")]
    def footer(canvas,doc):
        canvas.saveState()
        w,h=A4
        canvas.setStrokeColor(LINE);canvas.line(43,h-34,w-43,h-34)
        canvas.setFont("Helvetica",8);canvas.setFillColor(MUTED)
        canvas.drawString(43,h-27,"DATA MINING & MACHINE LEARNING  /  PHISHGUARD ML")
        canvas.line(43,32,w-43,32);canvas.drawString(43,21,"Technical report • Educational prototype")
        canvas.drawRightString(w-43,21,f"Page {doc.page}")
        canvas.restoreState()
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    print(report)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--student1",default="Ezziddin Zaben - 12217880",help="Full name and university ID")
    parser.add_argument("--student2",default="Ahmad Abu Ghdaib - 12217835",help="Full name and university ID")
    args=parser.parse_args()
    main(args.student1,args.student2)
