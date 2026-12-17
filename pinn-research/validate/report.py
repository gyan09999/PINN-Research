import json,csv
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle
from xml.sax.saxutils import escape
for n,file in [('D','DejaVuSans'),('B','DejaVuSans-Bold'),('S','DejaVuSerif')]:pm.registerFont(TTFont(n,'/usr/share/fonts/truetype/dejavu/'+file+'.ttf'))
c=Canvas('Validation.pdf',pagesize=(595,842));c.setTitle('PINN holdout validation')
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
 label(46,801,'NUMERICAL PHYSICS     /     HOLDOUT VALIDATION', 'B',9,teal);label(437,801,'16 DEC 2026','B',9,muted)
 label(46,31,'PINN ENSEMBLES     •     CONSERVATION LAWS','B',8,muted);label(509,31,'%02d   /   03'%n,'B',8,teal)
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
page('01  /  Internal validation','Does agreement predict accuracy?','The pilot’s severe Buckley–Leverett undercoverage did not recur in the primary fit. Local undercoverage did recur in other equations. The entropy effect depended on the training seeds.')
h('What changed')
p('I fitted 40 new networks across four equations and tested them on 400 held-out initial-value problems. A further 20 fits probed seed dependence in Buckley–Leverett. These are independent problem draws within the same study. They do not constitute external replication. The earlier single-problem networks and interval multipliers were not reused.')
c.drawImage('Coverage.png',46,y-284,width=495,height=284);y-=298
h('The largest discrepancy')
p('Shallow-water velocity reached 94.64% coverage across the grid and 28.38% around the shock. The nominal target applies to a random location, so this local shortfall can coexist with good marginal coverage. Each problem contributes one proportion to each reported mean.')
note('Decision: retain the local coverage question. The current evidence does not justify claiming a stable correction to the predicted mean or a universal effect of the penalty.')
page('02  /  Paired comparisons','Accuracy and coverage diverged','Each row compares five models without the entropy penalty against five with it. Error is the mean over problems of the ensemble mean’s root mean squared error in the shock window.')
table(['Field','Off','On','Change','95% paired interval'],[
['Buckley–Leverett','.2043','.2441','+.0398','+.0376 to +.0419'],
['Burgers','.4623','.4489','−.0134','−.0155 to −.0112'],
['Water depth','.1622','.1609','−.0013','−.0032 to +.0006'],
['Water velocity','.1524','.1512','−.0012','−.0026 to +.0003'],
['Euler density','.0835','.0722','−.0114','−.0116 to −.0111'],
['Euler velocity','.5615','.4992','−.0623','−.0660 to −.0585'],
['Euler pressure','.1254','.1094','−.0160','−.0170 to −.0149']],[132,62,62,75,172])
p('Intervals use 5,000 paired bootstrap draws of whole test problems. They condition on the trained ensembles and the calibration sample. They exclude uncertainty from retraining. Buckley–Leverett was the primary comparison. Other fields are exploratory, with no multiplicity adjustment.',size=9.5)
h('Buckley–Leverett at the primary window')
p('The penalty increased error on all 100 test problems. Mean spread rose from 0.0219 to 0.1794. The median error-to-spread ratio fell from 11.35 to 1.34. Coverage improved from 64.06% to 95.88% as mean width increased from 0.530 to 0.778. Interval score fell from 2.166 to 0.881, where lower is better. The improved bands did not imply a better centre.')
h('Post hoc replication with the same problems')
table(['Seed group','RMSE off / on','Coverage off / on','Width off / on'],[
['41–45   primary','.204 / .244','64.1% / 95.9%','.530 / .778'],
['101–105','.239 / .218','59.9% / 95.3%','.555 / .661'],
['106–110','.236 / .239','90.7% / 95.5%','.692 / .765'],
['101–110 pooled','.237 / .221','37.3% / 80.4%','.475 / .592']],[125,120,138,120])
p('Pooling reuses the preceding ten models and recalibrates their bands. Excluding seed 43 from the primary penalised ensemble changed mean error to 0.206 and coverage to 37.31%. This is a sensitivity check. Every fitted model remains in the primary analysis.',size=9.9)
page('03  /  Methods and limitations','What the validation establishes','A matched internal test of parametric control-volume PINNs, with pre-scoring protocol and training code checksums in the archive. No new correction function was fitted.')
h('Sampling and training')
p('Per family, independently sample 64 training, 80 calibration and 100 test steps. Position is uniform on [0.40, 0.56]. Inputs are relative position x minus step location, time and left parameter. Translation is built into the model. The substantive generalisation test is interpolation across left states. Both arms use identical starts and collocation points.')
table(['Equation','Varied left quantity','Fixed data'],[
['Buckley–Leverett','Saturation 0.82–1.00','Right 0, unit mobility ratio'],
['Burgers','State 0.65–1.15','Right 0, flux u²/2'],
['Shallow water','Depth 1.55–2.25','Right 1, rest, gravity 1'],
['Euler','Pressure 0.65–1.10','Sod otherwise, gamma 1.4']],[133,157,213])
p('Each model uses 16 tanh units, 320 space–time boxes and three Gauss points per face. It minimises squared flux imbalance, a boundary and initial loss weighted by 40, and a positive mathematical entropy residual penalty of weight zero or one. All 60 runs hit 600 L-BFGS iterations. Exact profiles enter evaluation and calibration only. Every reference passed flux-jump, entropy-sign and global balance checks.')
h('Calibration and robustness')
p('At t = 0.20 draw one cell per calibration problem. Use rank 77 of 80 absolute ensemble errors divided by sample spread plus 0.000001. Multiply the test spread with the same floor by that factor. Evaluate on 800 centres and within 0.02 of the exact right front. The front location is used only for evaluation. No conditional coverage is guaranteed.')
p('The primary Buckley–Leverett error increase persisted at radii 0.01 and 0.04 and with three seeds. Resampling the calibration locations 1,000 times produced a 5th–95th percentile range of 90.0–97.7% for penalised five-model front coverage. This measures cell choice only.')
p('Limitations include one training bank per family, fixed quadrature samples, optimisation limits and unbounded outputs. In the primary Buckley–Leverett arms, 16.91% and 17.33% of member predictions at test cells lay outside [0,1]. Raw outputs were retained. An external group and a fresh test bank would be needed for independent confirmation.',size=9.6)
print(n,y);c.save()
