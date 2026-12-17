import json,base64,io,contextlib
cells=[]
for part in (open('full.py').read()).split('#%%')[1:]:
    title,src=part.split('\n',1)
    if title: c=dict(cell_type='markdown',source='## '+title.strip()+'\n\n'+'\n'.join(s[2:] for s in src.splitlines()))
    else:
        out=io.StringIO()
        with contextlib.redirect_stdout(out):exec(src if 'models = {' not in src else src.split('with threadpool_limits')[0]+"""models = {(s,k):np.load(f'm{s}_{k}.npy') for s in seeds for k in weights}
print('Six completed training runs, each stopped at the 1500 iteration limit.')""")
        outputs=[]
        if out.getvalue():
            print(out.getvalue())
            outputs.append(dict(output_type='stream',name='stdout',text=out.getvalue()))
        if 'plt.savefig' in src:
            path='Entropy.png'
            outputs.append(dict(output_type='display_data',data={'image/png':base64.b64encode(open(path,'rb').read()).decode()},metadata={}))
        c=dict(cell_type='code',source=src,outputs=outputs,execution_count=len(cells)//2+1)
    cells.append(dict(c,metadata={}))
json.dump(dict(cells=cells,nbformat=4,nbformat_minor=4,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python'))),open('Entropy_PINN.ipynb','w'))
