import json,base64,io,contextlib
cells=[]
for part in (open('lab.py').read()+open('net.py').read()+open('improved.py').read()).split('#%%')[1:]:
    title,src=part.split('\n',1)
    if title: c=dict(cell_type='markdown',source='## '+title.strip()+'\n\n'+'\n'.join(s[2:] for s in src.splitlines()))
    else:
        out=io.StringIO()
        with contextlib.redirect_stdout(out):exec(src)
        outputs=[]
        if out.getvalue():
            print(out.getvalue())
            outputs.append(dict(output_type='stream',name='stdout',text=out.getvalue()))
        if 'plt.savefig' in src:
            path='Sod_hybrid.png' if 'Sod_hybrid' in src else 'Sod_PINN.png' if 'Sod_PINN' in src else 'Sod.png'
            outputs.append(dict(output_type='display_data',data={'image/png':base64.b64encode(open(path,'rb').read()).decode()},metadata={}))
        c=dict(cell_type='code',source=src,outputs=outputs,execution_count=len(cells)//2+1)
    cells.append(dict(c,metadata={}))
json.dump(dict(cells=cells,nbformat=4,nbformat_minor=4,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python'))),open('Sod_hybrid.ipynb','w'))
