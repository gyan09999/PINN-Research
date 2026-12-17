import json,csv
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle
from xml.sax.saxutils import escape
for n,file in [('D','DejaVuSans'),('B','DejaVuSans-Bold'),('S','DejaVuSerif')]:pm.registerFont(TTFont(n,'/usr/share/fonts/truetype/dejavu/'+file+'.ttf'))
c=Canvas('Influence.pdf',pagesize=(595,842));c.setTitle('PINN member influence')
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
 label(46,801,'NUMERICAL PHYSICS     /     MEMBER INFLUENCE', 'B',9,teal);label(437,801,'16 DEC 2026','B',9,muted)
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
page('01  /  Mechanism','Why one member mattered','Seed 43 put the Buckley–Leverett front too far to the right. That error inflated the disagreement used to set the band width. Removing the model improved the prediction but exposed the other models’ shared error.')
c.drawImage('Front_shift.png',46,y-282,width=494,height=282);y-=294
table(['Primary test at t = 0.20','Five members','Without 43'],[
['Mean shock RMSE','0.2441','0.2060'],
['Mean local sample deviation','0.1622','0.0242'],
['Calibration multiplier','2.399','5.733'],
['Mean full interval width','0.7784','0.2771'],
['Shock coverage','95.88%','37.31%']],[238,138,127])
p('Each curve averages 100 profiles after aligning their reference jumps. The green region contains 32 cells per problem. Seed 43 contributed 78.63% of the sum of squared deviations from the five-member mean across that region. The other four predictions cluster around a smooth transition and miss the sharp jump together.')
note('The most inaccurate member made the uncertainty band look more reliable. Simply deleting that member would cut coverage by 58.56 percentage points.')
page('02  /  Attribution','Separating three sources of influence','Deleting one model changes the centre, pointwise spread and calibration multiplier. Switching one quantity at a time gives a different answer depending on the order of the switches.')
h('An exact accounting of the change')
p('At each test cell the band is the ensemble mean plus or minus q times the sample standard deviation with 0.000001 added. The multiplier q is the 77th of 80 sorted absolute calibration errors normalised by the same spread rule. One location is sampled per independent calibration case. I recomputed all three quantities after each deletion.')
p('For each of the eight combinations of original and reduced quantities, I measured the fraction covered. I averaged each component’s incremental effect across all six possible switch orders. This Shapley decomposition allocates the observed change exactly. It does not establish a causal effect of a training parameter.')
table(['Switch after removing 43','Contribution to coverage'],[
['Centre','+4.00 percentage points'],
['Spread','−74.66 percentage points'],
['Calibration multiplier','+12.09 percentage points'],
['Total change','−58.56 percentage points']],[246,257])
p('Individual values are rounded. As a direct check, switching only the spread, while holding the original mean and multiplier, lowered coverage from 95.88% to 14.81%. A higher multiplier after deletion offset part of that loss.')
h('Why a five-member ensemble is vulnerable')
p('Let D be the sum of squared deviations about the ensemble mean at one location. Deleting member i removes M/(M − 1) times its squared deviation because the remaining mean also moves. This identity holds after summing over locations. For M = 5 the theoretical maximum share is 80%. Seed 43 reached 78.63%, leaving only 1.71% of the original D after recentering. This is a sum of squares, distinct from the sample variance.')
p('Across seven fields, two penalty settings and five deletions, the largest absolute contribution came from the multiplier 39 times, spread 29 times and centre twice. These 70 comparisons share models. The counts describe this audit and do not estimate population frequencies.')
page('03  /  Robustness','Could training explain the shift?','The front position is the linearly interpolated downward crossing of half the exact left trace. On the original 800-cell grid, a median shift of +0.04216 is about 34 cells. All five original models had one crossing per case.')
h('New cases and a longer optimisation budget')
table(['Evaluation bank','All five','Without 43','Median shift of 43'],[
['Original, 600 steps','95.88%','37.31%','+0.04216'],
['Fresh, 600 steps','94.20%','56.80%','+0.04234'],
['Original, 1,800 steps','99.78%','50.19%','+0.03994'],
['Fresh, 1,800 steps','98.11%','48.48%', '+0.04028']],[185,83,99,136])
p('The fresh bank uses 80 new calibration and 200 new test problems drawn from the same parameter ranges. Each model was also restarted from its saved weights for 1,200 additional L-BFGS steps. Seed 43’s objective fell from 0.1947 to 0.1374 but its location error persisted. All runs reached the iteration limit. This does not establish convergence.')
p('With the original weights, deletion reduced coverage in all 1,000 redraws of the calibration cells on each bank. These redraws reuse fitted networks and cases. They isolate cell selection only.')
h('Eight controlled initialisation swaps')
p('I retrained with seed 43’s initial hidden layer and four other output layers, then reversed the roles. The four other hidden layers paired with output 43 gave median shifts below 0.001 in magnitude. Hidden 43 paired with output 41 produced a shift of −0.03466. The other three pairings with hidden 43 gave shifts below 0.002 in magnitude.')
p('The direction can reverse and the error can disappear. The experiment implicates sensitivity to the starting combination. It does not prove a unique cause in either layer. The training cases and integration boxes stayed fixed, and raw outputs may exceed physical bounds.')
note('Recommendation: use member deletion as a diagnostic. Before changing the ensemble, repeat the test with new training samples and integration boxes. Keep the fresh bank reserved for reporting.')
print(n,y);c.save()
