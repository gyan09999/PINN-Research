import fitz,os
from PIL import Image
a=fitz.open('PINN_compendium.pdf');print(len(a),len(a.get_toc()),os.path.getsize(a.name))
assert len(a)==1000
issues=[];links=0;mins=[]
for i,p in enumerate(a):
 s=p.get_text()
 if len(s)<350 or '�' in s or f'{i+1:04d}  /  1000' not in s:issues.append((i+1,len(s)))
 for b in p.get_text('blocks'):
    if b[2]>591 or b[0]<4 or b[3]>838:issues.append((i+1,b[:4]))
 links+=len(p.get_links())
print(issues[:10],len(issues),links)
for name,num in [('Research_abstract',1),('Review_and_methods',60)]:
 d=fitz.open();d.insert_pdf(a,from_page=0,to_page=num-1)
 if num==1:
    d[0].draw_rect((480,799,590,838),fill=(1,1,1),color=(1,1,1))
 else:
    d.set_toc([r for r in a.get_toc() if r[2]<=num])
 d.set_metadata({'title':name.replace('_',' ')})
 d.save(name+'.pdf',garbage=4,deflate=True)
for idx,pages in enumerate([[1,2,13,33,50,60],[61,86,201,403,678,1000]]):
 im=Image.new('RGB',(1080,1020),'#ddd')
 for j,num in enumerate(pages):
    pix=a[num-1].get_pixmap(matrix=fitz.Matrix(.595,.595))
    im.paste(Image.frombytes('RGB',(pix.width,pix.height),pix.samples),(360*(j%3),510*(j//3)))
 im.save('/tmp/b%d.jpg'%idx,quality=93)
