from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import *
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from PIL import Image as PI
import matplotlib, os, json, pandas as pd
d=os.path.join(matplotlib.get_data_path(),"fonts/ttf")
for n,f in [("S","DejaVuSerif"),("SB","DejaVuSerif-Bold"),("SI","DejaVuSerif-Italic"),("SBI","DejaVuSerif-BoldItalic")]:
    pdfmetrics.registerFont(TTFont(n,f"{d}/{f}.ttf"))
pdfmetrics.registerFontFamily("S",normal="S",bold="SB",italic="SI",boldItalic="SBI")
ss=getSampleStyleSheet()
B=ParagraphStyle("B",fontName="S",fontSize=9.5,leading=14,spaceAfter=6,alignment=4)
H1=ParagraphStyle("H1",fontName="SB",fontSize=14,leading=18,spaceBefore=10,spaceAfter=8,textColor=colors.HexColor("#1f3a5f"),keepWithNext=1)
H2=ParagraphStyle("H2",parent=H1,fontSize=11,leading=15,spaceBefore=8,spaceAfter=5)
C=ParagraphStyle("C",fontName="SI",fontSize=8,leading=11,alignment=1,spaceAfter=10)
BL=ParagraphStyle("BL",parent=B,leftIndent=14,bulletIndent=3,spaceAfter=3,alignment=0)
CELL=ParagraphStyle("CL",fontName="S",fontSize=7.8,leading=10)
R=json.load(open("results.json"))
W=A4[0]-4*cm
s=[]
def p(t): s.append(Paragraph(t,B))
def h1(t): s.append(Paragraph(t,H1))
def h2(t): s.append(Paragraph(t,H2))
def bl(items):
    for i in items: s.append(Paragraph(i,BL,bulletText="•"))
    s.append(Spacer(1,4))
nf=[0]; nt=[0]
def fig(name,cap,width=1.0,maxh=13*cm):
    nf[0]+=1; path=f"figures/{name}.png"; w,h=PI.open(path).size
    fw=W*width; fh=fw*h/w
    if fh>maxh: fw,fh=fw*maxh/fh,maxh
    s.append(KeepTogether([Image(path,fw,fh),Paragraph(f"Figure {nf[0]}. {cap}",C)]))
def tab(rows,cap,widths=None,bold_row=None):
    nt[0]+=1
    data=[[Paragraph(f"<b>{c}</b>" if i==0 else str(c),CELL) for c in r] for i,r in enumerate(rows)]
    t=Table(data,colWidths=widths or [W/len(rows[0])]*len(rows[0]),repeatRows=1)
    st=[("LINEABOVE",(0,0),(-1,0),1,colors.black),("LINEBELOW",(0,0),(-1,0),.6,colors.black),
        ("LINEBELOW",(0,-1),(-1,-1),1,colors.black),("VALIGN",(0,0),(-1,-1),"MIDDLE"),
        ("TOPPADDING",(0,0),(-1,-1),2),("BOTTOMPADDING",(0,0),(-1,-1),2)]
    if bold_row: st.append(("BACKGROUND",(0,bold_row),(-1,bold_row),colors.HexColor("#dde6f0")))
    t.setStyle(TableStyle(st))
    s.append(KeepTogether([Paragraph(f"{cap if cap.startswith("Table ") else f"Table {nt[0]}. {cap}"}",C),t,Spacer(1,10)]))

# title page
T=ParagraphStyle("T",fontName="SB",fontSize=22,leading=29,alignment=1)
M=ParagraphStyle("M",fontName="S",fontSize=12,leading=20,alignment=1)
s+=[Spacer(1,5*cm),Paragraph("Classifying Seven Dry Bean Varieties from Shape Measurements",T),Spacer(1,.8*cm),
    Paragraph("Dataset: Dry Bean Dataset",M),Spacer(1,2*cm),
    Paragraph("AID 311: Mathematics of Data Science<br/>Course Project",M),Spacer(1,1.5*cm),
    Paragraph("Jamal Elshenawy<br/>ID: 320240181<br/>Section 4, AID",M),Spacer(1,1.5*cm),
    Paragraph("December 2026",M),PageBreak()]

h1("1. Brief summary")
p("This project predicts which of seven dry bean varieties a bean belongs to, using 16 measurements taken from its image. After removing 68 duplicate records, 13,543 beans were split into 80% training and 20% test data. A support vector machine (SVM) with an RBF kernel on nine correlation-filtered features was selected by cross-validation. It reached <b>92.32% test accuracy and 0.9345 macro F1</b>, against 26.17% and 0.0593 for a majority-class baseline. A one-way ANOVA showed that compactness differs strongly between varieties (η² = 0.82). PCA showed that four components hold 95.0% of the variance, but models using only those four lost about 3.6 to 4.3 points of macro F1.")

h1("2. Research question and motivation")
p("<b>Research question:</b> how accurately can the variety of a dry bean be predicted from 16 shape measurements, and how much of that information survives dimensionality reduction?")
p("Sorting seed by variety matters for uniform seed quality, and doing it by eye is slow. The dataset suits a mathematics of data science project for three reasons: all predictors are numeric, several are strongly related to each other (which gives PCA and SVD something real to work on), and there are seven classes, so group comparisons are meaningful.")

h1("3. Dataset and methods")
h2("3.1 Dataset")
p("The Dry Bean Dataset [1, 2] was built by photographing beans with a high-resolution camera, segmenting each bean and measuring it. It has 13,611 records, 16 numeric predictors (12 dimension measurements and 4 shape factors) and one target, <i>Class</i>, with seven values. The task is multiclass classification. The copy used here is the one linked in the course list on Kaggle [3].")
h2("3.2 Data quality and cleaning")
bl(["Types: the predictors are integers or real numbers; the class is text.",
    "Missing values: none. Non-positive measurements: none.",
    "Duplicates: 68 exact duplicate rows, all of the Horoz variety. They were removed before splitting so that the same record could not appear in both training and test data. Horoz went from 1,928 to 1,860 records.",
    "Encoding: none needed for the predictors. The class labels are used directly by scikit-learn.",
    "Outliers: values outside 1.5 interquartile ranges were counted overall and within each variety (Appendix, Table A1). Many are explained by the large Bombay beans or by natural variation. All values are physically possible, so none were removed."])
h2("3.3 Split and preprocessing")
p("The data was split 80/20 with stratification (random seed 42): 10,834 training and 2,709 test beans. Scaling, feature selection, PCA and the hypothesis test used the training set only. Standardisation, z = (x − mean) / standard deviation, is needed because Area is in the tens of thousands while the shape factors are below 1, and SVM, logistic regression and PCA all depend on scale. The scaler and PCA were placed inside a scikit-learn pipeline, so during cross-validation they were refitted on each training fold.")
h2("3.4 Feature selection and reduction")
p("None of the columns is an identifier and all describe the bean, but many are near copies of each other. A correlation filter removed any feature with |r| > 0.95 against an earlier column. It dropped seven: " + ", ".join(R["dropped"]) + ". The nine kept are " + ", ".join(R["kept"]) + ". Each dropped feature was removed because of a near-duplicate; for MajorAxisLength that partner is Perimeter, which was also dropped, and its correlation with the retained Area is 0.93. The filter was computed once on the whole training set, not inside each fold. It does not use the class labels, so the effect on the cross-validation scores should be very small. PCA on the standardised features was used as a second representation.")
h2("3.5 Models and evaluation")
p("Three classifiers were compared: a baseline that always predicts the most frequent class; multinomial logistic regression, which draws linear boundaries; and an SVM with an RBF kernel (C = 1, gamma = 'scale'), which draws curved ones. Each real model was trained on all 16 features, the 9 filtered features and 4 principal components. Models were selected by 5-fold stratified cross-validation on the training set, using macro F1 so that every variety counts equally. The test set was used only to report performance. Hyperparameters were not tuned.")

h1("4. Results")
h2("4.1 Exploration")
desc=pd.read_csv("tables/descriptive_statistics.csv",index_col=0)
def f(v): return f"{v:,.0f}" if abs(v)>=1000 else (f"{v:.2f}" if abs(v)>=10 else (f"{v:.4f}" if abs(v)>=.01 else f"{v:.5f}"))
tab([["Feature","Mean","Median","Std. dev.","Min","Max"]]+[[i]+[f(v) for v in r] for i,r in desc.iterrows()],
    "Descriptive statistics of the 13,543 cleaned records (lengths and areas in pixels).",[3.8*cm]+[(W-3.8*cm)/5]*5)
fig("01_class_distribution","Class frequencies. Dermason (3,546) is almost seven times as common as Bombay (522).",.75)
p("The classes are imbalanced, so accuracy alone could hide weak results on small classes. This is why precision, recall and F1 are reported too. Area has a mean (53,048) well above its median (44,580), a right skew caused mainly by the large Bombay beans.")
fig("02_boxplots_by_class","Four features by variety (training set).")
p("Figure 2 shows that each variety has something distinctive: Bombay is by far the largest, Horoz has the highest aspect ratio (it is elongated), and Seker is the roundest and most compact. Dermason, Sira, Cali and Barbunya overlap on several of these.")
fig("03_area_vs_compactness","Size against compactness (training set).",.72)
p("Using only size and compactness, Bombay, Seker and Horoz already form fairly clear groups, while Dermason and Sira, and Cali and Barbunya, touch or overlap.")

h2("4.2 Correlation and covariance")
p("Pearson's r is the covariance divided by the product of the standard deviations, so it lies between −1 and 1 and does not depend on units. Covariance does depend on units: the matrix (saved with the code) is dominated by Area and ConvexArea only because their numbers are large, which is why correlation is shown here.")
fig("04_correlation_heatmap","Pearson correlations between the predictors (training set).",.95)
tab([["Feature pair","r"]]+[[f"{a} and {b}",f"{v:+.4f}"] for a,b,v in R["high_corr_pairs"][:6]],"The six strongest correlations.",[9*cm,3*cm])
p("Area and ConvexArea are almost identical (r = 0.9999) because beans have nearly convex outlines. Compactness falls as aspect ratio rises (r = −0.99): longer beans are less compact. Pearson's r only captures linear association and is affected by extreme values; some pairs here are linked by formulas that are not linear (for example, EquivDiameter is proportional to the square root of Area). Spearman's rank correlation was therefore also computed and saved with the code. Neither measure says anything about causation, and neither applies to the class label, which has no order. For that, grouped comparisons are used (Appendix, Table A2).")

h2("4.3 Hypothesis test: does compactness differ between varieties?")
a=R["anova"]
p("H0: the mean compactness is the same for all seven varieties. H1: at least one mean differs. Significance level α = 0.05. The test was run on the 10,834 training beans.")
p("<b>Assumptions.</b> Observations are treated as independent, since each record is a separate bean. Normality: the Q-Q plots are close to straight lines for most varieties, but the Shapiro-Wilk test rejects exact normality for six of seven, with clear departures for Horoz (right skew) and Seker (heavy tails). Equal variances: Levene's test rejects it. Because two assumptions are not fully met, Welch's ANOVA and the Kruskal-Wallis test were run as checks.")
tab([["Test","Statistic","p-value","Purpose"],
     ["One-way ANOVA",f"F(6, 10827) = {a['F']:,.0f}","&lt; 0.001","main test"],
     ["Welch ANOVA",f"F(6, {a['welch_df2']:,.0f}) = {a['welch_F']:,.0f}","&lt; 0.001","unequal variances"],
     ["Kruskal-Wallis",f"H(6) = {a['kruskal_H']:,.0f}","&lt; 0.001","no normality assumption"],
     ["Levene (median)",f"W = {a['levene_W']:.2f}","&lt; 0.001","assumption check"]],"Hypothesis test results.",[3.6*cm,5*cm,2.4*cm,W-11*cm])
fig("05_qq_plots","Q-Q plots of compactness within each variety.")
p(f"<b>Interpretation.</b> H0 is rejected by all three tests. With more than 10,000 beans even tiny differences would be significant, so the effect size matters more than the p-value: η² = {a['eta2']:.2f}, meaning about 82% of the variation in compactness is between varieties and 18% within them. The test says that at least one mean differs, not which ones; a post-hoc test would be needed for that.")

h2("4.4 PCA and SVD")
p("PCA finds perpendicular directions of greatest variance in the standardised training data. SVD writes the same matrix as Z = UΣV<super>T</super>. The rows of V<super>T</super> are the principal directions and σ<sub>i</sub>²/(n − 1) is the variance along direction i. The code checks numerically that both methods give the same variances.")
fig("06_pca_scree","Explained variance. The dashed line marks 95%.",.85)
tab([["Components kept","1","2","3","4","5","6"],
     ["Cumulative variance"]+[f"{v:.1%}" for v in R["cumulative_variance"][:6]],
     ["Rank-k squared error"]+[f"{1-v:.1%}" for v in R["cumulative_variance"][:6]]],
     "Information kept and lost.",[4.4*cm]+[(W-4.4*cm)/6]*6)
p("Four components keep 95.0% of the variance, so 5.0% is lost. By the Eckart-Young theorem, the truncated SVD with k = 4 is the best rank-4 approximation of Z in the least-squares sense, and its relative squared error equals that lost share. The last singular values are very small (the ratio of largest to smallest is about 2,200), which confirms that some columns are almost linear combinations of others.")
fig("08_svd","Singular values and reconstruction error.")
p("The loadings (Appendix, Table A3) give a rough meaning to the components. PC1 (55.5%) contrasts size measurements with shape factors. PC2 (26.4%) contrasts compact beans with elongated ones, together with size. PC3 is mainly Solidity and ShapeFactor4, and PC4 is mainly Extent.")
fig("07_pca_2d","Training beans projected on the first two components.",.75)

h2("4.5 Model comparison")
rows=[["Model","Features","CV macro F1","Train acc.","Test acc.","Macro P","Macro R","Macro F1","Weighted F1"]]
best=None
for i,r in enumerate(R["results"]):
    rows.append([r["model"],r["features"],f"{r['cv_f1_macro']:.4f} ± {r['cv_f1_std']:.4f}",f"{r['train_accuracy']:.2%}",f"{r['test_accuracy']:.2%}",
                 f"{r['precision_macro']:.3f}",f"{r['recall_macro']:.3f}",f"{r['f1_macro']:.3f}",f"{r['f1_weighted']:.3f}"])
    if (r["model"],r["features"])==(R["best"]["model"],R["best"]["features"]): best=i+1
tab(rows,"All models. The shaded row was selected by cross-validation. P = precision, R = recall.",
    [3*cm,1.9*cm,2.3*cm]+[(W-7.2*cm)/6]*6,best)
p("Weighted recall is not listed separately because it always equals accuracy. Both real models beat the baseline by a very wide margin. SVM is ahead of logistic regression for every representation, but by little. The filtered and full feature sets perform almost the same (differences are smaller than the spread between folds), so seven features could be removed without a measurable loss.")
fig("10_model_comparison","Test macro F1 by feature representation. The axis starts at 0.85.",.8)
fig("09_confusion_matrices","Confusion matrices on the test set for the best version of each model (rows are true classes).")
tab([["Variety","Precision","Recall","F1","Test beans"]]+[[k,f"{v['precision']:.3f}",f"{v['recall']:.3f}",f"{v['f1-score']:.3f}",f"{v['support']:.0f}"] for k,v in R["per_class"].items()],
    "Per-class results of the selected SVM.",[4*cm]+[(W-4*cm)/4]*4)

h1("5. Discussion and limitations")
h2("5.1 Which approach answers the question best")
p("The RBF SVM on nine features is the strongest choice here: it had the highest cross-validation and test scores and uses fewer inputs. Logistic regression is within about half a point of test accuracy and is easier to explain, so it would be a reasonable choice if simplicity mattered more than that margin.")
h2("5.2 Errors")
p("The selected model makes 208 errors on 2,709 test beans. Dermason and Sira account for 90 of them (47 Dermason predicted as Sira, 43 the reverse), which matches the overlap seen in Figures 3 and 7. Sira has the lowest F1 (0.873). Barbunya is most often confused with Cali (16 beans). Bombay is classified perfectly because its size separates it from everything else.")
h2("5.3 What dimensionality reduction cost")
p("Using four principal components lowered test macro F1 from 0.933 to 0.897 for the SVM and from 0.930 to 0.888 for logistic regression. PCA keeps the directions with the most variance without looking at the class labels, so a direction with little variance can still help separate two varieties. The nine filtered features did better, but they are also more inputs than four components, so this is not a comparison at equal size.")
h2("5.4 Overfitting")
p("For the selected model, training accuracy is 93.48% and test accuracy 92.32%, a gap of about 1.2 points. The other models have gaps of 0.7 points (logistic regression) or close to zero (PCA versions), except the SVM on all features at about 1.3. Cross-validation scores are close to the training and test figures. There is little sign of overfitting.")
h2("5.5 Limitations")
bl(["The images come from one computer vision setup. Pixel measurements would change with a different camera or distance, so the model may not transfer without recalibration.",
    "Only seven varieties are covered; any other bean would be forced into one of them.",
    "Only shape and size are used, not colour or texture, which could help separate Dermason from Sira.",
    "Hyperparameters were not tuned and there was a single train/test split.",
    "The ANOVA covers one feature, and no post-hoc comparison was made."])

h1("6. Conclusion")
p("Shape measurements alone identify the variety of a dry bean with about 92% accuracy on unseen records. Much of the 16-feature table is redundant: nine filtered features perform as well as all of them. Four principal components describe most of the variation but not all the class information. The main difficulty that remains is telling Dermason from Sira, and adding colour or texture features would be a sensible next step to test.")

h1("7. References")
for r in ["[1] Koklu, M. and Ozkan, I. A. (2020). Multiclass classification of dry beans using computer vision and machine learning techniques. <i>Computers and Electronics in Agriculture</i>, 174, 105507. https://doi.org/10.1016/j.compag.2020.105507",
 "[2] Dry Bean Dataset. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/602/dry+bean+dataset",
 "[3] Dry Bean Dataset on Kaggle. https://www.kaggle.com/datasets/muratkokludataset/dry-bean-dataset",
 "[4] Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python. <i>Journal of Machine Learning Research</i>, 12, 2825-2830. Version 1.9.1.",
 "[5] Virtanen, P. et al. (2020). SciPy 1.0: fundamental algorithms for scientific computing in Python. <i>Nature Methods</i>, 17, 261-272. Version 1.18.1.",
 "[6] Harris, C. R. et al. (2020). Array programming with NumPy. <i>Nature</i>, 585, 357-362. Version 2.5.3.",
 "[7] McKinney, W. (2010). Data structures for statistical computing in Python. <i>Proceedings of the 9th Python in Science Conference</i>. pandas version 3.0.5.",
 "[8] Hunter, J. D. (2007). Matplotlib: a 2D graphics environment. <i>Computing in Science and Engineering</i>, 9(3), 90-95. Version 3.11.2.",
 "[9] Waskom, M. L. (2021). seaborn: statistical data visualization. <i>Journal of Open Source Software</i>, 6(60), 3021. Version 0.13.2."]:
    s.append(Paragraph(r,ParagraphStyle("r",parent=B,leftIndent=18,firstLineIndent=-18,alignment=0)))

h1("Appendix")
out=pd.read_csv("tables/outliers.csv",index_col=0)
tab([["Feature","Outliers, all beans","Outliers, within variety"]]+[[i,int(r.iloc[0]),int(r.iloc[1])] for i,r in out.iterrows()],"Table A1. Values outside 1.5 interquartile ranges.",[5*cm,4*cm,4*cm])
cmn=pd.read_csv("tables/class_means.csv",index_col=0)
tab([["Feature"]+[c.title() for c in cmn.columns]]+[[i]+[f(v) for v in r] for i,r in cmn.iterrows()],"Table A2. Class means (training set).",[2.7*cm]+[(W-2.7*cm)/7]*7)
ld=pd.read_csv("tables/pca_loadings.csv",index_col=0)
tab([["Feature"]+list(ld.columns)]+[[i]+[f"{v:+.3f}" for v in r] for i,r in ld.iterrows()],"Table A3. Loadings of the first four principal components.",[4*cm]+[2.2*cm]*4)

def foot(c,doc):
    if doc.page>1: c.setFont("S",8); c.drawCentredString(A4[0]/2,1.1*cm,str(doc.page))
SimpleDocTemplate("Dry_Bean_Report.pdf",pagesize=A4,leftMargin=2*cm,rightMargin=2*cm,topMargin=1.8*cm,bottomMargin=1.8*cm,
                  title="Dry Bean Classification - AID 311",author="Jamal Elshenawy").build(s,onFirstPage=foot,onLaterPages=foot)
