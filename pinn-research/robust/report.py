import json,csv
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle
from xml.sax.saxutils import escape
for n,file in [('D','DejaVuSans'),('B','DejaVuSans-Bold'),('S','DejaVuSerif')]:pm.registerFont(TTFont(n,'/usr/share/fonts/truetype/dejavu/'+file+'.ttf'))
c=Canvas('Estimator.pdf',pagesize=(595,842));c.setTitle('PINN uncertainty estimator')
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
 label(46,801,'NUMERICAL PHYSICS     /     BAND VALIDATION', 'B',9,teal);label(437,801,'16 DEC 2026','B',9,muted)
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
page('01  /  Main result','More stable bands, uneven accuracy','A median-based estimator was less sensitive to the loss of any one model across all seven fields. It still missed the nominal 95% target around shocks. Stability and coverage answer different questions.')
c.drawImage('Stability.png',46,y-266,width=495,height=266);y-=277
h('What changed in Buckley–Leverett?')
p('The baseline uses a mean prediction and the standard deviation of five members. The candidate centres the band on their median. It learns its width from earlier reference errors at points with similar ensemble disagreement and spatial variation. This allows a band to stay wide even when the models agree on a smoothed front.')
p('On 200 new problems the worst single deletion moved shock coverage by 38.91 percentage points for the baseline and 3.53 for the candidate. Deleting seed 43 alone took baseline coverage from 94.09% to 55.19%. Candidate coverage moved from 92.28% to 94.53%. The candidate’s largest change occurred when seed 44 was removed.')
p('In two further five-member Buckley groups the maximum shift fell from 51.28 to 2.48 and from 37.14 to 5.77 points. These groups use distinct network seeds on the same problem draws.')
note('The evidence supports a more stable uncertainty estimate on this benchmark. It does not establish a universal correction, a new mathematical theorem or guaranteed local coverage.')
page('02  /  Performance','How much accuracy did stability cost?','The arrows compare the baseline with the candidate. Each result uses all five primary members, 200 test problems and 32 cells around the reference shock per problem.')
table(['Field','Coverage (%)','Mean width','Interval score'],[
['Buckley–Leverett','94.1 → 92.3','0.714 → 0.562','0.870 → 0.614'],
['Burgers','51.3 → 93.6','0.301 → 1.460','9.668 → 2.659'],
['Water depth','31.3 → 88.7','0.243 → 0.376','2.265 → 0.576'],
['Water velocity','32.1 → 88.4','0.222 → 0.372','2.246 → 0.557'],
['Euler density','85.7 → 79.2','0.195 → 0.165','0.319 → 0.438'],
['Euler velocity','79.6 → 82.5','1.330 → 0.927','3.682 → 5.537'],
['Euler pressure','78.2 → 85.0','0.263 → 0.228','0.795 → 0.741']],[130,118,118,137])
p('Lower interval scores are better. The score adds 40 times the distance outside a band to its full width. Compare scores within each row because the fields have different scales. The median centre reduced shock RMSE only for the primary saturation field, from 0.2434 to 0.2054. The other six fields had higher RMSE.')
h('Does the width alone explain the gain?')
p('For Burgers the candidate band was 4.86 times wider. Rescaling it to the baseline mean shock width reduced coverage to 42.97%, below the baseline’s 51.33%. In Buckley–Leverett, matching the larger baseline width produced 99.97% coverage. These are retrospective comparisons using test-window widths, unsuitable as prospective calibration settings.')
h('Uncertainty in the primary comparison')
p('Across 2,000 paired bootstrap samples of whole Buckley test problems, the candidate’s shock coverage change was −1.81 percentage points (95% percentile interval −2.91 to −0.75). The mean interval score change was −0.257 (−0.273 to −0.241). These intervals condition on fitted weights and calibration. They exclude retraining and calibration uncertainty.')
note('The candidate used 100 reference-labelled development problems per family. The baseline used no such extra data. A comparison of the two alone cannot isolate the median’s contribution.')
page('03  /  Reproducibility','Design and independent checks','The study reused 30 frozen, entropy-penalised networks. All 2,400 problem draws were newly generated. Evaluation was internal, at dimensionless time 0.20 and within the original ranges of initial conditions.')
h('Training the interval estimator')
p('For each equation, split complete problems into 100 development, 300 calibration and 200 test cases. Let c be the median prediction and d be 1.4826 times the median absolute deviation from c. On an 800-cell grid, calculate the absolute difference between c at 16 cells to the left and right, clipping indices at the endpoints.')
p('Split this variation signal at its development percentiles 50, 75, 87.5, 93.75, 96.875 and 98.4375. Divide disagreement into thirds. In each of 21 groups use the development 95th percentile absolute error as scale. Pool by variation if fewer than 80 cell values are available. The scale floor is 0.000001. This estimates error magnitude, without fitting a signed bias term.')
p('On one uniformly chosen cell per calibration problem, divide the absolute error by its scale. Multiply the scale by the 286th smallest of the 300 scores to obtain a half-width. This targets marginal coverage for exchangeable cases and random cells. The reference location defines only the evaluation window, ±0.02 from the shock.')
h('Controls and verification')
p('A uses mean and standard deviation. B uses median and scaled median absolute deviation. C uses the mean and the error table. D uses the median and the error table. Each deletion refits the scale and multiplier. In Buckley–Leverett, B alone gave 66.75% shock coverage and C gave 91.58%. A robust centre alone was insufficient.')
p('A separate prediction implementation reloaded all nine fitted tables and reproduced the multiplier, coverage and width. In 500 post hoc calibration-cell redraws the candidate had smaller worst-case changes in 78.6% to 100% of redraws by field. These repeat the same cases. Neither sensitivity check tests a new training population.')
p('The physical bounds and optimisation limitations of the earlier networks remain. Bands can extend beyond physical limits. This estimator requires example solutions, a fixed grid and a matching problem distribution. A fresh time and parameter regime should be tested before adoption.',size=9.6)
print(n,round(y));c.save()
