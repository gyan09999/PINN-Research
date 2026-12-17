import json,csv
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle
from xml.sax.saxutils import escape
for n,file in [('D','DejaVuSans'),('B','DejaVuSans-Bold'),('S','DejaVuSerif')]:pm.registerFont(TTFont(n,'/usr/share/fonts/truetype/dejavu/'+file+'.ttf'))
navy='#172E45';teal='#006F68';muted='#425B6A';n=0
def label(x,y,s,f='D',size=10,col=navy):
 c.setFillColor(col);c.setFont(f,size);c.drawString(x,y,s)
def p(s,f='D',size=10.6,col=navy,after=11,x=46,width=503):
 global y
 q=Paragraph(escape(s),ParagraphStyle('a',fontName=f,fontSize=size,leading=size*1.46,textColor=col));h=q.wrap(width,800)[1];y-=h;q.drawOn(c,x,y);y-=after
def h(s):p(s,'B',13,teal,5)
def note(s):
 global y
 y-=6;c.setFillColor('#E5F4F0');c.rect(46,y-49,503,49,fill=1,stroke=0);y-=8;p(s,'B',10,teal,0,56,480);y-=19
def table(head,rows,widths):
 global y
 for i,row in enumerate([head]+rows):
  c.setFillColor(navy if i==0 else ('#EAF2F5' if i%2 else '#F5F8FA'));c.rect(46,y-23,503,23,stroke=0,fill=1);xx=53
  for v,b in zip(row,widths):
   assert pm.stringWidth(v,'B' if not i else 'D',9)<b-4,v
   label(xx,y-15,v,'B' if not i else 'D',9,'#ffffff' if i==0 else navy);xx+=b
  y-=23
 y-=14
import numpy as np,fitz,os,sys
sys.path.insert(0,'robust')
from reference import reference
refs=json.load(open('refs.json'))+json.load(open('extra_refs.json'))
c=Canvas('PINN_compendium.pdf',pagesize=(595,842),pageCompression=1)
title='Ensemble member influence and local coverage instability in physics-informed neural networks for conservation laws'
c.setTitle(title);c.setAuthor('Research compendium')
orange='#B44A20';floor=[];toc=[]
def start(part,title,kind=0):
 global n,y
 if n:
  floor.append((y,n))
  c.showPage()
 n+=1;y=768
 c.bookmarkPage('p'+str(n))
 label(46,801,part.upper(),'B',9,teal);label(459,801,'16 DEC 2026','B',9,muted)
 label(46,28,'PINN ENSEMBLES    /    CONSERVATION LAWS','B',8,muted)
 label(490,28,f'{n:04d}  /  1000','B',8,teal)
 if n>2:
  label(345,28,'CONTENTS    02','B',8,teal)
  c.linkRect('', 'p2',(340,24,435,40),relative=0,thickness=0)
 if kind<2:
  c.addOutlineEntry(title,'p'+str(n),level=kind,closed=True)
 toc.append([n,part,title])
def page(k,t,lead):
 start('Synthesis   /   '+k.split('   /   ')[-1],t)
 p(t,'S',22);p(lead,'D',11.6,muted,19)
def go(num,title):
 global y
 label(47,y,title,'D',10);label(491,y,str(num),'B',10,teal);c.linkRect('','p'+str(num),(45,y-4,545,y+12),relative=0,thickness=0);y-=24
def anchor(i):
 a=refs[i-1]
 return f'[{i}]  {a[0]}  ·  {a[1]}'
start('Research abstract   /   Computational physics', 'Research abstract')
p(title,'S',22,navy,19)
h('Abstract')
abstract=['Ensembles of physics-informed neural networks can agree on an inaccurate solution near a discontinuity. We examine how deleting one trained member changes the coverage of prediction intervals and whether a more robust estimate of local error reduces this sensitivity.',
'We evaluate entropy-penalised ensembles on the inviscid Burgers, Buckley–Leverett, shallow-water and compressible Euler equations. Each family contributes 100 development, 300 calibration and 200 held-out problems. A baseline combines the ensemble mean and sample standard deviation. A second estimator centres intervals on the median and learns an error scale from ensemble disagreement and spatial variation. Both use split conformal calibration at a nominal 95% marginal level. We remove each member in turn, refit the interval estimator and measure coverage around the reference shock.',
'Across seven fields, the median-based estimator reduced the largest absolute coverage change after deletion. For Buckley–Leverett saturation, this change fell from 38.91 to 3.53 percentage points. Mean shock-region root mean squared error decreased from 0.2434 to 0.2054, but coverage fell from 94.09% to 92.28%. Across the other six fields, point prediction error increased. For Burgers, the candidate’s wider bands accounted for much of the apparent coverage improvement.',
'These results distinguish stability under member deletion from local calibration and point accuracy. The comparison is internal to a fixed time and parameter range. It motivates independent tests across training designs before making claims about generalisation or theoretical guarantees near discontinuities.']
for a in abstract:p(a,'D',11.35,after=15)
h('Keywords')
p('Physics-informed neural networks • conservation laws • ensemble sensitivity • split conformal prediction • local coverage • shock waves','D',10,muted)
start('Reading guide   /   linked contents','Contents and search scope')
p('How to use this compendium','S',22)
p('This volume combines a 36-source review with a reproducible record of the project’s own experiments. Select a row to open that section. The analytical appendices contain internal results and do not add to the number of studies reviewed.')
y-=8
for num,t in [(3,'Narrative review  /  physical models, ensembles and coverage'),(9,'Stability, resampling and mathematical novelty'),(13,'Study comparisons  /  one primary source per page, references 1–36'),(49,'Analytical appendix A  /  methods, checks and results'),(61,'Appendix B  /  140 leave-one-member-out comparisons'),(201,'Appendix C1  /  Buckley–Leverett, 200 held-out cases'),(401,'Appendix C2  /  Burgers, 200 held-out cases'),(601,'Appendix C3  /  Shallow water, 200 held-out cases'),(801,'Appendix C4  /  Euler, 200 held-out cases')]:go(num,t)
h('Search and selection')
p('The initial review screened three SciSpace searches on PINN ensembles, weak entropy methods and calibration. Sixty returned records included duplicates. Fourteen records plus ten complementary sources formed the initial set. A targeted web and preprint update added twelve works on optimisation, diversity, resampling, conditional coverage and risk control. The final register lists the first author and year of the version used. Select either paper title on a comparison page to open its source.')
p('Priority went to work that changes a specific inference or experimental control. Evidence includes abstracts, indexed summaries, publisher pages and selected full-text passages. Papers on classification, inverse problems and forecasting supply analogies. They do not validate the present forward solvers. This narrative search is selective, includes preprints and does not establish priority.')
note('For the short route read pages 1–12 and 49–60. The source comparisons are on pages 13–48. The final 940 pages are an experimental reference atlas.')
page('01   /   Research assessment','Shared prediction error and uncertainty near shocks','How reliably does disagreement among entropy-penalised physics-informed neural networks identify their errors near discontinuities?')
h('Main finding')
p('Several seeds can learn nearly the same rounded front. If they all place it a little too far downstream, the predictions can cluster tightly on the wrong side of the true jump. Ensemble spread then measures how consistently the networks made the mistake. A useful reliability test must examine the error of their mean as well as their dispersion.')
p('The literature addresses three parts of this problem separately. Weak formulations address discontinuities [1–3, 17]. Ensemble methods address variability and training stability [7–9, 15–16]. Conformal methods address prediction coverage under a specified sampling design [10–14, 19, 23]. The useful question is how the three interact when the front moves.')
h('What the pilot adds')
p('In the Buckley–Leverett example, empirically scaled intervals covered 93% of the full grid but only 8 of 32 locations around the front. In the Burgers example all 32 locations were covered, but the mean interval was 2.61 units wide for a solution spanning one unit. One experiment illustrates missed errors, the other the cost of hiding them. Both are exploratory results from the supplied pilot.')
h('Recommended research question')
p('Across independent initial-value problems, does an entropy penalty change the component of front error that survives ensemble averaging? At matched interval width, can a correction learned on other problems reduce missed shocks?')
note('The promising contribution is a controlled comparison of shared errors and local coverage. The squared-error identity and spread–error comparison have clear precedents [15, 24].')
page('03   /   Conservation laws','What an entropy penalty can establish','A network can conserve a quantity in an average sense and still represent the wrong discontinuity. The type of residual determines what training can detect.')
h('The difficulty with a smooth residual')
p('For a scalar conservation law, a discontinuous solution need not have ordinary derivatives at its jump. A smooth network approximating a jump across a narrow layer can produce large pointwise derivatives. Chaumet and Giesselmann [2] analyse this difficulty and motivate weaker residual norms. Penalising large derivatives may make a broad transition easier to optimise even when the reference is sharp.')
h('Three ways to encode the physics')
p('De Ryck, Mishra and Molinaro [1] use a min–max formulation based on the Kružkov family of entropies for scalar equations. Patel and colleagues [17] instead integrate fluxes over space–time control volumes. That design tests balances across faces and makes boundary contributions explicit. These approaches differ in the test functions and entropy information they supply.')
p('Oubarka and colleagues [3] combine control-volume conservation and entropy inequalities. Their 2026 preprint includes Burgers, shallow water and Euler experiments, a direct overlap with three pilot cases. Their scalar convergence analysis should not be treated as a proof about neural uncertainty or about systems of equations.')
h('Consequences for this study')
p('The scalar pilot used one quadratic entropy pair. The Buckley–Leverett flux is nonconvex. A small sampled penalty for that pair alone does not justify claiming that the full family of entropy inequalities holds. The Euler implementation also uses a different, pointwise training objective. A fair comparison should vary one factor at a time.')
p('Mathematical entropy typically uses a nonpositive production inequality. Physical gas entropy uses the opposite sign. Record both the sign convention and the definition of the entropy pair in every experiment. Test held-out control volumes at several sizes.')
note('Use “entropy-penalised PINNs” for the present models. Reserve stronger claims for an admissibility test or theorem with matching assumptions.')
page('04   /   Closest physical benchmarks','Why Buckley–Leverett is informative','The saturation front joins a continuous expansion to a jump. A single average over the spatial domain combines two distinct approximation problems.')
h('What earlier studies already cover')
p('Diab and colleagues [4] explored architectures and hard enforcement of initial and boundary data for Buckley–Leverett. Rodriguez-Torrado and colleagues [5] used attention to represent a sharp saturation front. Both point to design choices that can affect front location independently of the entropy coefficient.')
p('Fraces Gasmi and colleagues [20] study uncertain porous-medium properties through parameterised PINNs. In that setting, input randomness can alter the physical front. The present pilot fixes the physical inputs and changes initial network weights. It estimates a different source of variability. A result about random permeability cannot validate a band constructed from optimiser seeds.')
h('A way to separate two failure mechanisms')
p('For the unit mobility-ratio flux f(u) = u² / [u² + (1 − u)²], with a unit left state and zero right state, the tangent construction gives the left trace 1/√2. The speed is f(1/√2) divided by 1/√2. This gives an independent location for evaluating the jump without supplying it to the network.')
p('Record signed location error, transition width and the errors in both limiting states. If all seeds shift the front together, the location error persists after averaging. If they predict different sharp locations, averaging itself broadens the jump. A smooth ensemble average alone does not distinguish these cases.')
h('Decision for the next run')
p('For scalar problems, declare the front estimator and multiple-crossing rule in advance. Use a predicted indicator for any operational band. The exact shock position may define a diagnostic window only after predictions have been frozen. Report any missing or spurious front explicitly.')
note('Run a translated initial step as a control. A predictor that memorises a fixed location may look reliable on later times from the same trajectory.')
page('05   /   Ensemble error','What survives ensemble averaging?','An ensemble can be internally consistent and externally inaccurate. The distinction is algebraic, but diagnosing its cause requires a sampling design.')
h('An established decomposition')
p('At a fixed location let eᵢ be member i’s signed error against a common reference, d the member mean error, M the member count and s² the sample variance across predictions. Expanding the square and summing cancels the cross-term. The result is the equally weighted squared-error ambiguity identity [15].')
note('Mean member squared error = d² + [(M − 1) / M] s². For three seeds the coefficient on sample variance is 2/3.')
p('The pilot divides the spatial mean of d² by the spatial mean of member squared error. That fraction measures how much sampled squared error remains after averaging. With independent identically distributed seeds, the expected d² contains the squared seed-population bias plus seed variance divided by M. A high empirical fraction alone cannot identify persistent bias.')
h('A dependence hidden in the pilot diagnostics')
p('Let R equal the root mean square of d divided by the root mean square spread. For a common window with nonzero spread, the reported fraction C satisfies C = R² / [R² + (M − 1)/M]. Thus R and C encode the same information for fixed M. The Buckley–Leverett values 13.54 and 99.64% are one result expressed twice. The median of pointwise ratios is a distinct statistic.')
h('Independent evidence to retain')
p('Report signed location errors, individual seed profiles and the spatial correlation of errors alongside interval scores. Adjacent cells share the same fitted functions and reference jump. A correlation near one can arise from a common spatial shape. It does not supply hundreds of independent observations.')
p('Spread–error verification also has a long history in forecasting [24]. A deterministic reference and PINN initialisations do not become exchangeable forecast members by analogy. Treat one on the ratio axis as numerical equality only.')
page('06   /   Competing explanations','What does uncertainty mean here?','The literature uses uncertainty for several different quantities. Each needs its own target and its own test.')
h('Optimisation weights and predictive intervals')
p('Zhao and colleagues [6] use learned uncertainty weights and a gradient-based mask to improve shock training. This is close prior work on the optimisation side. A variance parameter learned to balance losses has no automatic interpretation as the width required to cover a reference value. Evaluate such a method on both its profile errors and its independently calibrated intervals.')
h('Agreement as a training signal')
p('Haitsiukevich and Ilin [7] exploit ensemble agreement to guide training. The pilot motivates a failure test for that strategy. Among points with low disagreement, measure the fraction with large reference error. Set the low-spread threshold on development cases and freeze it before testing. Compare against a baseline that uses only predicted gradient magnitude.')
h('Diversity and model discrepancy')
p('Shukla and colleagues [8] compare Bayesian and repulsive ensemble methods for inverse flow inference. Li and colleagues [9] add distance awareness. Both suggest useful comparators. Their uncertainty targets differ from error in a forward discontinuous solution. Rahaman and Thiery [16] give a classification example where ensembling and calibration interact. Its empirical effect size does not transfer to PDE regression.')
p('Zou and colleagues [21] model discrepancy when the assumed equations are incomplete. Here the pilot uses a known equation with an analytical reference. First test numerical and representation error. A learned correction that improves the benchmark would not itself show that the physical law was misspecified.')
h('Practical interpretation')
p('Following the broader scientific machine learning comparison in [18], keep point accuracy, width, coverage and computational cost separate. For diversity experiments, change initialisations, collocation sets and architecture in distinct arms. Otherwise a change in spread has no single interpretation.')
page('07   /   Statistical reliability','Which values should a band cover?','A randomly selected cell, a front region and an entire unseen solution define different statistical questions.')
h('Precedents for adaptive bands')
p('Podina and colleagues [10] apply conformal prediction to PINNs. Yu and colleagues [11] develop locally adaptive PINN intervals using a conditional quantile estimator. A claim to have introduced adaptive PINN intervals would therefore be too broad. Compare any proposed correction with a locally scaled interval and an unscaled baseline.')
p('Harris and Liu [12] consider function-valued targets under local exchangeability. A recent fluid-surrogate manuscript [13] stratifies by flow regime. Chin [14] applies conformal methods to neural operators in heat conduction. These are nearby designs, with different observational units and regularity. Their results cannot supply a shock-specific guarantee for the pilot.')
h('Where the statistical guarantee stops')
p('Split conformal inference relies on exchangeability of calibration and future scores and an appropriate rank correction [23]. Marginal coverage need not hold at every feature value [19]. In the pilot, multiple times and cells from one initial condition are highly related. The empirical percentile is a useful baseline. It does not establish independent-case coverage.')
h('A design that can be checked')
p('For a simultaneous band on a prescribed grid, compute one score per independent problem by taking the maximum normalised error across that grid. For n exchangeable calibration problems and a 95% target, use rank ceil[0.95(n + 1)] among sorted scores. When the rank exceeds n the standard bound is unbounded. Nineteen is the first finite case count, and then the multiplier is the sample maximum.')
p('For pointwise marginal coverage, a different protocol can sample one location by a fixed rule per problem. A front-specific diagnostic can be computed separately. Any group used to select a band at prediction time must be identifiable without reference labels.')
note('Use interval score [22] as well as coverage. At 95%, each interval costs its width plus 40 times the distance of the truth outside the interval.')
page('Stability theory','Deleting a member or an observation?','The term stability describes several perturbations. A conclusion about one perturbation requires an argument before it can be applied to another.')
h('Three units of deletion')
p('In jackknife+ [36], removing an observation changes a fitted regression function. Its change at the query point enters the interval along with the held-out residual. A related bootstrap construction [26] uses predictors trained on resampled datasets. A member in that ensemble has a meaningful in-bag and out-of-bag relationship to observations.')
p('In our experiment each member sees the same training design. Deleting it changes the aggregator. The remaining networks stay frozen. We then refit any error table and recompute the calibration rank with the same calibration problems. This intervention estimates how much the reported region coverage depends on one member. It does not simulate losing an observation, and the out-of-bag rationale cannot be imported unchanged.')
h('Conditioning on the training sample')
p('Liang and Barber [25] study how stability assumptions support training-conditional inference. The conditioning concerns the particular data used for training. Removing seed 43 from an existing set of models leaves those data fixed. Even if the resulting band barely moves, training on different points might change the solution completely.')
h('A counterexample worth keeping')
p('Imagine five identical predictors that all shift the front in the same direction. Suppose the scale estimator has a positive floor. Removing any one member leaves every prediction and every scale unchanged. The calibration scores and selected rank also stay fixed. The deletion statistic is exactly zero even if the front is never covered. This logical example separates a sensitivity result from an accuracy claim.')
note('Use training perturbations for data stability, member deletion for dependence on a fitted ensemble, and new physical problems for predictive performance.')
page('Optimisation','How a common error can arise','A similarity between trained curves can arise from the function class, the optimiser, the sampling design or the conservation law. Only some of those mechanisms change with the seed.')
h('Common constraints can induce common mistakes')
p('Krishnapriyan and colleagues [34] examine optimisation failures even for modest PDE problems. Wang and colleagues [35] study unequal gradient contributions within composite losses. A scalar objective can decrease while different components compete. Measuring the final loss alone leaves open which term drove the decrease.')
p('For a front problem, consider two networks. One positions the transition accurately and smooths it heavily. Another produces a sharper transition at a displaced position. A sparse residual sample can rank these models differently from a dense evaluation of profile error. Test both width and displacement before interpreting a change in loss.')
h('What the ensemble represents')
p('Deep ensembles [32] provide a practical framework for predictive variability. B-PINNs [33] explicitly model noisy observations through a Bayesian formulation. In this experiment the physical inputs are fixed within a seed group. Predictions differ because the fitting procedure started from different weights. Their empirical spread cannot be interpreted directly as a posterior distribution over the underlying physical state.')
h('Experimental implication')
p('A useful factorial design would cross initial weights with new training problems and new quadrature samples. Repeat that design across solver budgets. Examine the signed shift for each cell of the design. If common error disappears only when quadrature changes, a seed-only ensemble was sampling too little of the relevant uncertainty.')
note('The eight initialisation swaps reported on page 51 varied starting weights only. They leave sampling and approximation error unresolved.')
page('Prior art','Which mathematical claims survive?','The estimator is a specific use of known ideas. A feature combination can deserve empirical study without supporting a priority claim for a new interval construction.')
h('Normalisation already provides the structure')
p('Lei and colleagues [27, equation 14] use absolute residuals divided by a fitted local scale. The prediction interval multiplies that scale by a calibration quantile. Yu and colleagues [11, Algorithm 1 in the preprint] apply a local quantile predictor and a multiplicative calibration step to PINNs. The candidate’s centre is an ensemble median and its fitted scale is a table. Setting the baseline scale to one and using that table as the local predictor gives the same interval form.')
p('The estimators differ in their features and fitting procedure. A binned empirical percentile and a learned quantile regression can disagree at the same input. The fact that both occupy the same family says little about which is more accurate at a moving front. That choice needs a comparison with a common reference budget.')
h('Where a comparison can add value')
p('Ochoa Rivera and colleagues [31] consider aggregation at the level of scores. This distinguishes two pipelines. In the first, models are combined before evaluating the residual. In the second, information from individual scores is combined. Model deletion can affect the ordering of errors differently under the two pipelines.')
h('Redundant constants')
p('Multiplying every disagreement value by a positive constant also multiplies its development quantile cut points by that constant. Group assignments stay fixed. Consequently the normal scaling convention for the median absolute deviation has no substantive role in the candidate’s bin membership. The same statement need not hold for an absolute threshold.')
note('A new theorem would need additional assumptions and a conclusion that is not already implied by existing conformal prediction or elementary ensemble algebra.')
page('Research agenda','From a diagnostic to a testable claim','The first decision is what a future interval should protect. A random cell, a cell in a predetermined regime and an entire trajectory are different prediction targets.')
h('Three prospective alternatives')
p('For a random location, draw one cell per independently generated problem and use a scalar nonconformity score. For a front-specific endpoint, predeclare a sampling rule that selects predicted high-variation regions without reference labels. For simultaneous coverage of a full discrete field, a maximum over the grid is a natural score. A claim about the continuous domain would need control between sampled locations.')
p('Gibbs and colleagues [29] formulate conditional requirements through a selected class of covariate shifts. Bates and colleagues [28] frame reliability in terms of a chosen loss and risk threshold. They suggest two distinct extensions. The first asks which groups need protection. The second asks how costly the misses are. Neither follows solely from a small deletion statistic.')
h('Proposed primary comparison')
p('Freeze a set of problem distributions, including parameter ranges not used in the current experiments. Fit each arm with the same label budget. Compare the maximum coverage shift under one deletion, subject to prespecified constraints on absolute interval score and point error. Use separate problem banks to choose the constraints and to report final performance.')
h('Disconfirming evidence')
p('Reject a blanket improvement claim if narrower intervals exclude the jump, if the point estimator deteriorates, or if stability arises from making all bands equally broad. Report the worst field and show its profile. Pooling raw errors across quantities with different scales can obscure precisely that failure.')
note('The next 36 pages compare individual sources. Evidence from the project’s own runs begins in the analytical appendices on page 49.')
assert n==12,n
comp=[line.strip().split('|') for line in open('comparisons.txt')]
assert len(comp)==36
with open('Source_matrix.csv','w',encoding='utf-8-sig') as fp:
 w=csv.writer(fp);w.writerow(['Source','Page','First author','Year','Record','Focus','Implication','Title','URL','Compare with','Review question','Interpretation','Comparison','Suggested test','Limit'])
 for i,(a,r) in enumerate(zip(refs,comp),1):w.writerow([i,i+12,*a,*r])
def study(idx):
 global y
 a=refs[idx-1];top=y
 p(anchor(idx)+'   /   '+a[2],'B',9,teal,3)
 p(a[5],'B',10.2,navy,5)
 c.linkURL(a[6],(46,y,549,top),relative=0,thickness=0)
 p(a[3],'D',10.6,muted,16)
for i,(j,q,interp,compare,act,limit) in enumerate(comp,1):
 j=int(j)
 start('Study comparison    /    %02d of 36'%i,q,0 if i in [1,7,13,19,25,31] else 1)
 p(q,'S',21,after=17)
 study(i);study(j)
 h('Interpretation');p(interp,size=11.1);p(compare,size=11.1)
 h('A discriminating test');p(act,size=11.1)
 note(limit)
 y-=18;go(12+j,'Related reading    /    '+anchor(j))
assert n==48
def read(path):return list(csv.DictReader(open(path+'.csv')))
names=['Buckley–Leverett','Burgers','Shallow water','Euler']
fields=[['Saturation'],['State u'],['Depth','Velocity'],['Density','Velocity','Pressure']]
labels=['Saturation','Burgers u','Water depth','Water velocity','Euler density','Euler velocity','Euler pressure']
pairs=[(j,l) for j in range(4) for l in range(len(fields[j]))]
out=[dict(np.load('atlas/%s_%s.npz'%pair)) for pair in pairs]
methods=['Mean + standard deviation','Median + absolute deviation','Mean + error table','Median + error table']
def appendix(title,lead):
 start('Appendix A    /    Internal analytical record',title)
 p(title,'S',21);p(lead,'D',11.5,muted,16)
def fig(path,height):
 global y
 c.drawImage(path,46,y-height,width=502,height=height,preserveAspectRatio=True);y-=height+13
appendix('Which experiment produced each result?','The study moved through several protocols. Compare figures within the same protocol before drawing conclusions across time. The charts and numerical tables in these appendices are project results.')
table(['Stage','Data source','Purpose'],[['Single tube','Sod trajectory','Compare an exact and numerical profile'],['Pilot','Four fixed steps','Identify local failure cases'],['Holdout','Vary position and state','Test interpolation on unseen cases'],['Influence','Saved and extended fits','Trace one-member sensitivity'],['Estimator','Separate case banks','Compare four interval methods']],[106,150,247])
h('Why the coverage percentages changed')
p('The pilot calibrated on early profiles from a single trajectory. The holdout study sampled separate physical problems. The estimator trial also changed the number of calibration cases and evaluated a median-based method. A movement from 25% to over 90% for saturation therefore does not measure the effect of one intervention.')
h('What remains fixed within the estimator comparison')
p('The estimator study used a grid of 800 cell centres, time 0.20, frozen five-member predictions, one bank of 100 development problems, one bank of 300 calibration problems and 200 test cases per physical family. The same cases and selected calibration cells were used for the four methods. Additional Buckley–Leverett seeds provide a model sensitivity check on the same case draws.')
h('Interpretive rule')
p('The shock window extends 0.02 on either side of the exact front and contains 32 locations. These 32 locations belong to one test problem. The panels on pages 201–1000 use that window only after the interval prediction step. They enable manual checks of aggregate conclusions.')
note('All outputs are dimensionless. Cases with values outside the physical range are retained to expose model errors. This record is an internal evaluation.')
appendix('A first test on independent cases','This earlier holdout compared paired models fitted with entropy penalty weights zero and one. Each field had 100 test problems. The held-out sample here differs from the estimator trial.')
fig('validate/Coverage.png',273)
h('What the primary comparison found')
p('Buckley–Leverett mean shock RMSE changed from 0.2043 to 0.2441 with the penalty. At the same time the mean ensemble spread grew from 0.0219 to 0.1794. The apparent improvement in interval coverage depended on a larger width. The point estimate itself moved further from the reference.')
p('On another five-member set of starts, saturation RMSE instead fell from 0.2385 to 0.2184. The paired test-problem confidence interval from a single ensemble could not express this seed dependence. Repeating the training process is a separate source of evidence.')
note('This experiment reused a single integration design per family and stopped all primary fits at 600 iterations. The results are conditional on that budget.')
appendix('Where one model moved the front','The curves below align 100 saturation profiles at the exact shock before averaging. This display uses ground truth for diagnosis. It is not an input to the interval estimator.')
fig('influence/Front_shift.png',275)
h('A distinction between bad predictions and useful disagreement')
p('The median position error for member 43 was +0.04216 in the original study. Its four peers had median errors below 0.0015 in magnitude. Member 43 worsened the mean while broadening the band. The reference passed through that broader interval more often.')
p('An additional 1,200 training iterations reduced member 43’s objective from 0.1947 to 0.1374, but the median displacement remained close to 0.040. Swapping the initial output weights sometimes eliminated the shift and sometimes reversed its direction. None of these tests established that a particular layer is uniquely responsible.')
note('Read the later, independent estimator comparisons on pages 61–80. Their results are based on a different calibration sample and test bank.')
appendix('An exact deletion identity','This is elementary finite-sample algebra. It helps interpret the size of the observed perturbation without making a novelty claim. See [15] and [30] for ensemble decompositions.')
h('Remove one member at a fixed position')
p('For M predictions with arithmetic mean m, let z be the removed value and D the sum of squared deviations about m. The remaining mean is m′ = m − (z − m)/(M − 1). Subtract the omitted squared deviation from D. Recentring the remaining observations from m to m′ subtracts another (M − 1)(m′ − m)².')
note('D′ = D − M(z − m)²/(M − 1). Since D′ is nonnegative, a member can account for at most (M − 1)/M of D when D is positive.')
h('Numerical example from the influence study')
p('Sum over locations first, applying the same deletion everywhere. Member 43 contributed 0.786336 of total squared deviations in the original window. With five members the maximum is 0.8. Removing that member left approximately 1.71% of the squared deviation sum. This calculation does not mean the mean interval width fell to 1.71% of its previous value.')
h('Why a calibration multiplier matters')
p('A sample variance divides by the remaining degrees of freedom. The width then uses the square root, a positive floor and a separately recomputed calibration multiplier. Even large changes to the deviation sum do not give an exact additive change to a coverage indicator.')
table(['Original influence bank','Full ensemble','After deletion'],[['Mean window RMSE','0.2441','0.2060'],['Mean sample deviation','0.1622','0.0242'],['Calibration multiplier','2.399','5.733'],['Coverage','95.88%','37.31%']],[210,143,150])
appendix('Why an interval can switch status','Here is a deterministic sensitivity calculation for any two bands. The result follows from the triangle inequality. It is included to organise the diagnostics, with no claim to priority.')
h('Define the margin')
p('For a reference y, centre c and nonnegative radius r, define the signed margin a = r − |y − c|. Coverage is the event a ≥ 0. A replacement band has centre c′ and radius r′. The reverse triangle inequality gives |a′ − a| ≤ |r′ − r| + |c′ − c|.')
h('A necessary condition for a change')
p('If the two inclusion indicators differ, the original margin must satisfy |a| ≤ |r′ − r| + |c′ − c|. Consequently the absolute change of average coverage cannot exceed the fraction of points satisfying that condition. Opposite switches can cancel. The bound remains valid even at a tied endpoint.')
note('The fraction of small margins matters. A tiny perturbation can change many decisions if the original endpoints cluster close to the reference.')
h('Separate scale and multiplier')
p('For r = qs and r′ = q′s′ with nonnegative terms, the change in radius is at most q|s′ − s| + s′|q′ − q|. Use of a table makes the scale piecewise constant. A small feature change near a cut point can change its group. This is one reason a derivative alone may fail to describe the observed sensitivity.')
h('Reading the empirical check')
p('Appendix B evaluates the margin condition on each deletion and reports its upper bound alongside the actual fraction switching and the net change. The calculation needs the reference. It does not forecast future coverage without labels. Endpoint ties are included with a numerical tolerance in the bound only.')
appendix('Attributing coverage changes','A single deletion changes the centre, the raw scale and the factor selected by calibration. Each combination of original and replacement components gives a different diagnostic band.')
h('Eight combinations')
p('Each bit below switches one quantity from the original five-member saturation fit to the version that omits seed 43. This is the earlier influence experiment. The intermediate mixtures are algebraic counterfactuals and are not separately calibrated.')
sw=[r for r in read('influence/counterfactuals') if r['sample']=='original' and r['omitted']=='43']
table(['Centre','Spread','Multiplier','Coverage'],[[r['switch_centre'],r['switch_spread'],r['switch_multiplier'],f"{float(r['coverage'])*100:.2f}%"] for r in sw],[100,115,138,150])
h('Average across switch orders')
p('For each of the six orders, record the coverage increment produced by each component at the moment it is switched. Average its six increments. In every order the increments telescope to the same total. This gives an exact additive accounting even though individual coverage decisions are nonlinear.')
p('The centre contributed +4.00 percentage points, the spread −74.66 and the multiplier +12.09. Before rounding, the total was −58.5625 points. This decomposition describes the fitted bands. It does not say what intervention on the training process would improve them.')
note('Changing only the spread reduced coverage to 14.81%. The larger multiplier after refitting offset part of that loss.')
appendix('Four interval estimators','All four methods use the same network outputs. Their differences are the centre, the source of their local scale and the information needed before calibration.')
table(['Code','Point estimate','Scale used before rank calibration'],[['A','Arithmetic mean','Sample standard deviation plus floor'],['B','Median','1.4826 times MAD plus floor'],['C','Arithmetic mean','Fitted table using local variation and SD'],['D','Median','Fitted table using local variation and MAD']],[57,140,306])
h('Local variation')
p('Take the absolute difference between predicted centres 16 cells to the left and right of the target. Clamp indices at the grid ends. This measures a change across a fixed spatial span. Oscillations that return to the same endpoint value can escape detection.')
h('Development error table')
p('The boundaries for variation are the 50th, 75th, 87.5th, 93.75th, 96.875th and 98.4375th percentiles. Intersect the seven groups with terciles of disagreement. The table stores the empirical 95th percentile of absolute reference error in each group. If a group has fewer than 80 cells, pool over the variation group. Use all development cells if that group is empty.')
h('Calibration and use')
p('With a floor of 0.000001, the score is absolute prediction error divided by the local scale. Use one independent random location per calibration problem. At 95% nominal coverage the ceiling of 301 times 0.95 is 286. Multiply the fitted scale by the 286th smallest calibration score.')
note('C and D have access to an additional 100 labelled development profiles. The A–D contrast changes both the centre and the scale model. Use B and C to interpret the difference.')
def matrix(metric):
 return [[labels[i]]+[f'{arr[k+"0"][:,metric].mean():.4f}' for k in 'ABCD'] for i,arr in enumerate(out)]
appendix('Point error and interval score','Each entry is a mean over the 200 problems for that family. The squared errors are averaged over 32 shock cells and square-rooted within each problem before averaging across cases.')
h('Shock-region root mean squared error')
table(['Field','A','B','C','D'],matrix(0),[143,90,90,90,90])
h('Mean interval score in the same window')
table(['Field','A','B','C','D'],matrix(3),[143,90,90,90,90])
p('A and C share their centre, so their RMSE values agree. The same holds for B and D. Within either pair, differences in score come entirely from the fitted half-widths. The interval score adds full width to 40 times the distance outside the band [22].')
note('The median helped saturation point error. For the remaining six fields the median had larger mean RMSE than the arithmetic mean on these cases.')
appendix('Coverage and width together','Coverage is a fraction from zero to one. Width is the full upper endpoint minus the lower endpoint in the variable’s units. Do not add scores or widths across unlike variables.')
h('Mean shock coverage')
table(['Field','A','B','C','D'],matrix(1),[143,90,90,90,90])
h('Mean shock width')
table(['Field','A','B','C','D'],matrix(2),[143,90,90,90,90])
p('For Burgers, D reached about 93.6% with a mean width of 1.46. When its mean local width was rescaled retrospectively to A’s value, coverage fell to 43.0%. That matched-width result uses test-window information and is only a diagnostic.')
note('In Euler velocity the score became worse despite higher coverage. A smaller number of misses can still carry a large penalty if they are far outside the interval.')
appendix('How stable is the deletion result?','The statistic is the largest absolute change in mean shock coverage after dropping one of five members and refitting the interval procedure. Values are percentage points.')
fig('robust/Stability.png',256)
h('Repeating the choice of calibration cells')
table(['Field','Median A','Median D','D smaller in 500 draws'],[[labels[i],f"{float(r['median_A'])*100:.2f}",f"{float(r['median_D'])*100:.2f}",f"{float(r['fraction_D_smaller'])*100:.1f}%"] for i,r in enumerate(read('robust/redraws'))],[130,98,98,177])
p('The redraws vary the cell in each calibration profile, with the profile bank and weights fixed. The fraction of draws favouring D is an empirical sensitivity summary. It is not the probability that D wins on an independent study.',size=10)
appendix('Sensitivity to training seeds','The saturation estimator was tested with three five-member groups. Problem draws are shared. Each group is evaluated using its own calibration and its own development table.')
stab=read('robust/stability')
table(['Starts','Method','Coverage','Removed','After','Max shift (pp)'],[[r['first_seed']+'–'+str(int(r['first_seed'])+4),r['method'],f"{float(r['full_coverage'])*100:.2f}%",r['worst_omission'],f"{float(r['coverage_after'])*100:.2f}%",f"{100*float(r['max_abs_change']):.2f}"] for r in stab if r['family']=='Buckley'],[83,75,85,74,75,111])
h('Reading the direction of the change')
p('The largest shift need not be a decrease. A drop in coverage after deleting a poor member may indicate that it was inflating spread. An increase can instead reflect a movement of the centre or a larger multiplier. The identity of the most influential member can therefore differ across A, B, C and D.')
p('Three groups do not support a population distribution over seed effects. The original five starts are used for the detailed deletion pages. The two additional groups are checks on how much the first comparison depends on a particular choice of starts.')
note('The four methods differ in label budget and calibration. A winner on stability alone need not be preferable for point prediction or interval efficiency.')
appendix('Guide to the analytical atlas','The next 940 pages support lookup and verification. Every page identifies a specific model deletion or test case. Use the page numbers below or the document bookmarks to navigate.')
h('Appendix B   /   140 sensitivity analyses')
table(['Field','A','B','C','D'],[[name]+[str(61+20*i+5*j)+'–'+str(65+20*i+5*j) for j in range(4)] for i,name in enumerate(labels)],[130,91,91,91,100])
p('Each group has five pages in seed order 41 through 45. Each page compares all 200 problems with and without the named member. Columns in the paired plots are ordered by the left state. Coverage switches are measured at the same 6,400 problem–cell pairs. The margin bound uses the definition on page 53.')
h('Appendix C   /   800 test cases')
p('Each family occupies 200 pages in test-index order, beginning on pages 201, 401, 601 and 801. Add the zero-based test index to the starting page. The original case-bank identifier equals the test index plus 400. The source matrix indexes the studies on pages 13–48.')
p('Dark lines show exact reference samples. The dashed line is the ensemble mean. Teal shows the median, and shading gives method D’s interval. Red dots mark missed reference values. Tables use full interval widths. No output was clipped to make a band look more accurate.')
note('For a compact narrative, return to page 2. The source register and comparisons can be read independently of the appendices.')
assert n==60,n
def line(x1,y1,x2,y2,col=muted,th=.6):
 c.setStrokeColor(col);c.setLineWidth(th);c.line(x1,y1,x2,y2)
def path(X,Y,col,lw=1,dash=False):
 c.setLineWidth(lw);c.setStrokeColor(col)
 if dash:c.setDash(3,2)
 q=c.beginPath();q.moveTo(X[0],Y[0])
 for xx,yy in zip(X[1:],Y[1:]):q.lineTo(xx,yy)
 c.drawPath(q);c.setDash()
def chart(order,delta,x,y,w,H,ti):
 label(x,y+H+10,ti,'B',9,navy)
 high=max(.001,abs(delta).max())
 label(x,y+H-4,f'+{high:.2f}','D',7,muted);label(x,y-1,f'−{high:.2f}','D',7,muted)
 x+=32;w-=32
 line(x,y+H/2,x+w,y+H/2)
 for ii,r in enumerate(delta[order]):
  xx=x+w*(ii+.5)/200
  line(xx,y+H/2,xx,y+H/2+r/high*H/2,orange if r>0 else teal,max(.5,w/200*.85))
 label(x,y-13,'Lower left state','D',7.5,muted);label(x+w-64,y-13,'Higher left state','D',7.5,muted)
def pct(a):return f'{100*a:.2f}%'
def pp(a):return f'{100*a:+.2f}'
def jump(i,k):return 201+200*pairs[i][0]+k
ledger=[]
for i,d in enumerate(out):
 j,l=pairs[i];truth=d['truth'][d['mask']].reshape(200,32)
 order=d['params'][:,1].argsort()
 for mid,key in enumerate('ABCD'):
  full=d[key+'0']
  for ix in range(1,6):
   red=d[key+str(ix)]
   a,h0=d[key+'0region'];b,h1=d[key+str(ix)+'region']
   m=h0-abs(a-truth);m1=h1-abs(b-truth)
   bound=(abs(m)<=abs(h1-h0)+abs(a-b)+1e-12)
   gain=(m<0)&(m1>=0);lost=(m>=0)&(m1<0)
   assert np.all(~(lost|gain)|bound)
   delta=red-full
   assert np.allclose((gain.astype(int)-lost).mean(1),delta[:,1])
   title=f'{labels[i]}   /   {key}   /   omit {40+ix}'
   start('Appendix B    /    Member deletion',title,0 if mid==0 and ix==1 else (1 if ix==1 else 2))
   p(title,'S',20,navy,5)
   p(f'{methods[mid]}   •   {names[j]}   •   200 paired problems','D',10,muted,13)
   table(['Diagnostic','Five fits','Four fits','Change'],[[lab,f'{full[:,col].mean():.5f}',f'{red[:,col].mean():.5f}',f'{delta[:,col].mean():+.5f}'] for col,lab in [(0,'Shock RMSE'),(1,'Shock coverage fraction'),(2,'Shock width'),(3,'Shock interval score'),(5,'Grid coverage fraction'),(8,'Calibration factor')]], [191,103,103,106])
   chart(order,100*delta[:,1],46,y-111,238,85,'Coverage change (points)')
   chart(order,delta[:,3],309,y-111,239,85,'Interval score change')
   y-=145
   h('Which inclusion decisions changed?')
   p(f'Of 6,400 window cells, {gain.sum():,} gained coverage and {lost.sum():,} lost it. The net shift was {pp(delta[:,1].mean())} percentage points. The actual switch rate was {pct((gain|lost).mean())}. The margin condition on page 53 allows up to {pct(bound.mean())} to switch.')
   h('Distribution across problems')
   p(f'Coverage fell in {sum(delta[:,1]<0)} problems, stayed fixed in {sum(delta[:,1]==0)} and rose in {sum(delta[:,1]>0)}. The middle half of changes ran from {pp(np.quantile(delta[:,1],.25))} to {pp(np.quantile(delta[:,1],.75))} points. Interval score improved in {sum(delta[:,3]<0)} cases. A negative score change favours deletion.')
   w=int(delta[:,3].argmax());v=int(delta[:,3].argmin())
   p('Inspect the two extremes below. The links open the original five-member profiles. The four-member changes are reported here.','D',9.5,muted)
   y-=7
   for k in [w,v]:go(jump(i,k),f'Case {k:03d}   /   score change {delta[k,3]:+.4f}   /   left state {d["params"][k,1]:.5f}')
   ledger.append([n,labels[i],key,40+ix,gain.sum(),lost.sum(),(gain|lost).mean(),bound.mean(),delta[:,1].mean(),delta[:,3].mean()])
assert n==200
xx=(np.arange(800)+.5)/800
def profile(d,k,shock,Y,H,showall,lab):
 c.saveState()
 truth=d['truth'][k];med,r=d['D'][:,k];mean=d['A'][0,k]
 if showall:
  indices=np.unique(np.r_[np.arange(0,800,4),np.where(abs(xx-shock)<.045)[0],799])
  lo=0.;hi=1.
 else:
  indices=np.where(abs(xx-shock)<=.060)[0]
  lo=shock-.06;hi=shock+.06
 X=86+(xx[indices]-lo)*454/(hi-lo)
 low=(med-r)[indices];high=(med+r)[indices];actual=truth[indices];m=med[indices];u=mean[indices]
 mn=min(low.min(),actual.min(),u.min());mx=max(high.max(),actual.max(),u.max())
 span=max(mx-mn,.001);mn-=.06*span;mx+=.06*span
 tr=lambda t:Y+(t-mn)*H/(mx-mn)
 label(46,Y+H+9,lab,'B',9,navy)
 for val in [mn,(mn+mx)/2,mx]:
  line(86,tr(val),540,tr(val),'#dce5e8',.5);label(46,tr(val)-2,f'{val:.3f}','D',7.5,muted)
 c.setFillColor('#d5efea');poly=c.beginPath();poly.moveTo(X[0],tr(low[0]))
 for x1,y1 in zip(np.r_[X,X[::-1]],tr(np.r_[low,high[::-1]])):poly.lineTo(x1,y1)
 poly.close();c.drawPath(poly,fill=1,stroke=0)
 for q in [shock-.02,shock+.02]:
  s=86+(q-lo)*454/(hi-lo)
  line(s,Y,s,Y+H,'#8c9293',.6)
 path(X,tr(u), '#9153a2',1,True);path(X,tr(m),teal,1.4);path(X,tr(actual),navy,1.25)
 c.setFillColor(orange)
 for x1,y1 in zip(X[(actual<low)|(actual>high)],tr(actual[(actual<low)|(actual>high)])):c.circle(x1,y1,1.25,stroke=0,fill=1)
 for v in np.linspace(lo,hi,5):label(77+(v-lo)*454/(hi-lo),Y-11,f'{v:.3f}','D',7,muted)
 c.restoreState()
def legend(Y):
 for X,txt,col in [(46,'Reference',navy),(132,'Mean  – –', '#9153a2'),(208,'Median',teal),(275,'Shading = D band',muted),(388,'Miss',orange),(430,'Grey = window',muted)]:label(X,Y,txt,'B',8.4,col)
def row(d,k,key,name):
 z=d[key+'0'][k]
 return [name,f'{z[0]:.4f}',f'{round(32*z[1])}/32',f'{z[2]:.4f}',f'{z[3]:.4f}',pct(z[5])]
def summarytable(rows):
 table(['Field / method','RMSE','Inside','Width','Score','Grid cover'],rows,[139,72,60,73,75,84])
def extrema(d,k):
 score=np.array([d[f'D{q}'][k,1] for q in range(6)])
 j=abs(score[1:]-score[0]).argmax()+1
 return 40+j,round(32*(score[j]-score[0]))
caseindex=[]
for j in range(4):
 indices=[p1 for p1,pair in enumerate(pairs) if pair[0]==j]
 records=[out[v] for v in indices]
 for k in range(200):
  d=records[0];loc,L=d['params'][k]
  sp=reference(j,xx,loc,L)[1];shock=loc+.2*sp
  start(f'Appendix C{j+1}    /    Held-out profiles    /    Bank {400+k}',f'{names[j]}   /   Case {k:03d}',0 if k==0 else (1 if k%25==0 else 2))
  label(46,750,f'{names[j]}    /    Case {k:03d}','S',19,navy)
  tname=['Left saturation','Left state','Left depth','Left pressure'][j]
  label(46,725,f'{tname} {L:.6f}     •     Step {loc:.6f}     •     Front {shock:.6f}     •     Time 0.20','D',9.5,muted)
  legend(704)
  if j<2:
   profile(d,k,shock,534,136,True,'Full domain    /    position x')
   profile(d,k,shock,355,130,False,'Front detail    /    position x')
   y=325
   summarytable([row(d,k,key,key+'   '+['Mean / SD','Median / MAD','Mean / table','Median / table'][mid]) for mid,key in enumerate('ABCD')])
   seed,diff=extrema(d,k);i=indices[0]
   msk=d['mask'][k];a=d['pred'][k][:,msk];t=d['truth'][k,msk]
   same=np.sum(np.all(a>t,0)|np.all(a<t,0))
   h('Local checks')
   p(f'All five errors had the same sign at {same} of 32 cells. For D, the maximum change in count after deletion was {abs(diff)} cells. '+(f'Omitting seed {seed} changed the count by {diff:+d}.' if diff else 'Every deletion kept the same count.'),size=10,after=7)
   p('Inside counts covered cells in the shock window. RMSE, width and score use the same window. Grid cover uses all 800 cells. The full-domain plot subsamples distant positions.','D',8.9,muted,5)
   y-=6;go(61+20*i+15+seed-41,'Method D   /   deletion audit for seed '+str(seed))
  else:
   for r,d in enumerate(records):
    profile(d,k,shock,(506-r*197 if j==2 else 558-r*133),154 if j==2 else 96,False,fields[j][r]+'    /    front detail, position x')
   y=282 if j==2 else 255
   summarytable([row(d,k,key,fields[j][r]+'   /   '+key) for r,d in enumerate(records) for key in 'AD'])
   if j==2:
    for r,d in enumerate(records):
     seed,diff=extrema(d,k)
     p(f'{fields[j][r]} • D   /   Largest change in covered cells after a single deletion: {diff:+d} with seed {seed} omitted.'.replace('deletion:','deletion was'),size=9.2,after=4)
   p('A uses mean and spread. D uses median and fitted scale. Inside, RMSE, width and score refer to the 32 shock cells. Grid cover uses all 800 cells. Lower scores are better.','D',8.7,muted,3)
  caseindex.append([n,names[j],k,400+k,loc,L,shock])
assert n==1000
floor.append((y,n));print('min bottom',sorted(floor)[:8]);c.save()
for file,header,rows in [('Deletion_index','page field method omitted gained lost switch_fraction margin_bound net_coverage_change score_change',ledger),('Case_index','page family test_index bank_index initial_position left_state front_position',caseindex),('Contents','page section title',toc)]:
 with open(file+'.csv','w',encoding='utf-8-sig') as fp:
  w=csv.writer(fp);w.writerow(header.split());w.writerows(rows)
