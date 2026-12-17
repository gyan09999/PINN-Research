import json,csv
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle
from xml.sax.saxutils import escape
for n,file in [('D','DejaVuSans'),('B','DejaVuSans-Bold'),('S','DejaVuSerif')]:pm.registerFont(TTFont(n,'/usr/share/fonts/truetype/dejavu/'+file+'.ttf'))
refs=json.load(open('refs.json'))
with open('PINN_evidence.csv','w',encoding='utf-8-sig') as f:
 w=csv.writer(f);w.writerow(['ID','First author','Year of version','Venue or record','Contribution','Implication for our study','Title','Source'])
 for i,r in enumerate(refs):w.writerow([i+1,*r])
c=Canvas('PINN_review.pdf',pagesize=(595,842));c.setTitle('Shared error and uncertainty near shocks | Extended literature review')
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
def page(k,t,lead):
 global n,y
 if n:print(n,round(y));c.showPage()
 n+=1;y=767
 label(46,801,'NUMERICAL PHYSICS     /     LITERATURE REVIEW', 'B',9,teal);label(437,801,'16 DEC 2026','B',9,muted)
 label(46,31,'PINN ENSEMBLES     •     CONSERVATION LAWS','B',8,muted);label(509,31,'%02d   /   11'%n,'B',8,teal)
 p(k.upper(),'B',9,teal,8);p(t,'S',22,navy,9);p(lead,'D',11.6,muted,19)
def table(head,rows,widths):
 global y
 for i,row in enumerate([head]+rows):
  c.setFillColor(navy if i==0 else ('#EAF2F5' if i%2 else '#F5F8FA'));c.rect(46,y-23,503,23,stroke=0,fill=1);xx=53
  for v,b in zip(row,widths):
   assert pm.stringWidth(v,'B' if not i else 'D',9)<b-4,v
   label(xx,y-15,v,'B' if not i else 'D',9,'#ffffff' if i==0 else navy);xx+=b
  y-=23
 y-=14
page('01   /   Research assessment','Shared prediction error and uncertainty near shocks','How reliably does disagreement among entropy-penalised physics-informed neural networks identify their errors near discontinuities?')
h('Main finding')
p('Several seeds can learn nearly the same rounded front. If they all place it a little too far downstream, the predictions can cluster tightly on the wrong side of the true jump. Ensemble spread then measures how consistently the networks made the mistake. A useful reliability test must examine the error of their mean as well as their dispersion.')
p('The literature addresses three parts of this problem separately. Weak formulations address discontinuities [1–3, 17]. Ensemble methods address variability and training stability [7–9, 15–16]. Conformal methods address prediction coverage under a specified sampling design [10–14, 19, 23]. The useful question is how the three interact when the front moves.')
h('What the pilot adds')
p('In the Buckley–Leverett example, empirically scaled intervals covered 93% of the full grid but only 8 of 32 locations around the front. In the Burgers example all 32 locations were covered, but the mean interval was 2.61 units wide for a solution spanning one unit. One experiment illustrates missed errors, the other the cost of hiding them. Both are exploratory results from the supplied pilot.')
h('Recommended research question')
p('Across independent initial-value problems, does an entropy penalty change the component of front error that survives ensemble averaging? At matched interval width, can a correction learned on other problems reduce missed shocks?')
note('The promising contribution is a controlled comparison of shared errors and local coverage. The squared-error identity and spread–error comparison have clear precedents [15, 24].')
page('02   /   Evidence base','How the evidence was selected','Focused narrative review of 24 sources. Numbered citations link the synthesis to the source register on pages 9–11 and the accompanying evidence matrix.')
h('Search design')
p('Three SciSpace queries returned 60 records before deduplication. They covered ensemble reliability in PINNs near shocks, weak entropy methods including Buckley–Leverett, and local calibration for PINNs and PDE surrogates. Fourteen records were selected across those searches. Additional web searches supplied ten complementary sources and checked author, venue and version details where available.')
p('Targeted searches combined “PINN” with ensemble disagreement, overconfidence, misspecification, Buckley–Leverett uncertainty, entropy inequalities and conditional coverage. Searches also followed the terms ambiguity decomposition, spread–error relationship and interval score. The review includes foundational work from 1994 onward and records available on 16 December 2026.')
h('Inclusion and interpretation')
p('The priority was direct overlap with shock approximation, multi-model errors or predictive coverage. Work on inverse flow reconstruction, weather ensembles and classification is included when it clarifies a particular comparison. Those results are indirect evidence for the present deterministic, forward problem. Duplicate preprints and journal versions were counted once where identified.')
p('Screening relied on abstracts, indexed summaries, publisher records and selected source passages. Some recent manuscripts have provisional status. The evidence matrix names the first author and the year of the cited version. “Indexed record” means that the publication venue was not independently confirmed.')
h('Limits of the search')
p('This review has no preregistered screening protocol, independent second reviewer or exhaustive citation audit. Differences in equations, sampling, optimisation and error measures preclude pooled effect sizes. Absence of an identical experiment here cannot establish priority.')
note('Reading order for a first pass: the entropy formulation [1, 17], the overlapping experiments [3], the ensemble identity [15] and the coverage limits [11, 19].')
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
page('08   /   Pilot audit and experiment','A test of shared front error','Internal pilot results at t = 0.20. Three entropy-penalised models per row. Each shock region contains 32 of 800 grid points. Rows share four initial-value problems.')
table(['Field','RMSE','Spread','Full coverage','Shock coverage'],[
['Euler density','.0537','.0249','96.75%','62.50%'],
['Euler velocity','.4642','.1893','94.63%','87.50%'],
['Euler pressure','.0833','.0465','94.13%','100%'],
['Burgers u','.3468','.2289','96.88%','100%'],
['Buckley–Leverett','.2680','.0198','93.00%','25.00%'],
['Water depth','.1665','.0266','95.25%','43.75%'],
['Water velocity','.1523','.0361','98.50%','100%']],[133,65,72,112,121])
p('RMSE and RMS spread refer to the shock window. The source is the supplied diagnostics.csv and coverage.csv. Calibration used earlier times on the same trajectories. All runs hit iteration limits. The Euler models used a different architecture and residual from the other problems. Some scalar predictions fell outside physical bounds. These checks limit causal interpretation.',size=9.6)
h('Proposed confirmatory design')
p('1. Generate separate development, calibration and test banks of complete problems. Vary step position and admissible states. Keep all times and grid refinements of a problem together. Use the same architecture, samples and training budget in paired penalty arms within each equation.')
p('2. Fit a signed correction on development problems only. Compare raw, width-only, adaptive-width and corrected-centre bands. Calibrate each arm independently on the same calibration cases. Freeze all choices before opening the test bank.')
p('3. Compare paired differences in front RMSE and interval score per problem. Resample whole problems within equation families. Report failures and sensitivity to window size, ensemble size and extra training. Retain an untouched replication set if model choices change.')
note('A correction earns support if it reduces error and interval score on unseen problems without unacceptable loss of coverage. Wider bands alone cannot establish improvement.')
for j in range(3):
 page('Source register   /   '+str(j+1)+' of 3',['Entropy, shocks and training','Calibration and ensemble methods','Foundations and verification'][j],'Select a title to open its source. Entries list the first author and cited version. The final line identifies the study’s role in this review.')
 for i in range(8*j,8*j+8):
  author,year,venue,con,imp,title,url=refs[i]
  top=y
  p('[%02d]   '%(i+1)+author+'   •   '+year+'   /   '+venue,'B',9,teal,2)
  p(title,'B',9.2,navy,2)
  c.linkURL(url,(46,y,549,top),relative=0)
  p(con,'D',9,muted,11)
print(n,round(y));c.save()
