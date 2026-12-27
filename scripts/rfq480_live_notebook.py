"""Execute the hardware notebook once, saving completed cells as we go."""
from pathlib import Path
import sys, os, logging
import nbformat as nb
from nbclient import NotebookClient
from rfq480 import ROOT, OUT, log
from textwrap import dedent
N = nb.v4
def code(s): return N.new_code_cell(dedent(s).strip())
def md(s): return N.new_markdown_cell(s)
path=ROOT/'notebooks/RFQ480_01_Hardware.ipynb'
cells=[md("""# Synthetic RFQs on IBM Fez
This notebook generates new quantum measurements. We use Faryad’s longer projection circuit with 84 synthetic inputs and randomized job assignment. There are no chronological repeats or zero-input controls in this run.

The saved outputs document the actual run. Replaying the notebook normally reads local records only. The separate launcher explicitly enables live work and skips completed jobs. All row numbers start at zero except CSV line numbers and batch numbers."""),
code("""
    from pathlib import Path
    import os, sys, logging, warnings
    logging.disable(logging.WARNING)
    root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'scripts/rfq480.py').exists())
    sys.path.insert(0,str(root/'scripts'))
    import rfq480 as r
    import numpy as np, pandas as pd
    from IPython.display import display
    out = r.OUT
    live = os.getenv('RFQ480_LIVE')=='yes'
    r.prepare()
    rows,X,J,mu,sd = r.selection()
    print('Original RFQs, selected RFQs, input features',4136,len(rows),X.shape[1])
    print('60 RFQs per day, randomly assigned to eight batches')
    display(pd.crosstab(rows.day,rows.batch))
    display(rows.head())
"""),md("""## Encoding and circuit
Each input is standardized using the full file, as in the previous audit. We multiply the hyperbolic tangent of one third of that value by 2π. This scaling uses no outcome column. It uses the distribution of later inputs, so the backtest is retrospective. The gate list gives the feature and multiplier used at each rotation. The same parameter can drive several rotations."""),
code("""
    from hsbcrep import pqfm
    ops = pqfm.pqfm(129,84,'longer')
    print('Data-dependent gates',pqfm.n_data_gates(ops))
    display(pd.DataFrame({'input':X.columns,'first RFQ':X.iloc[0].values,'scaled J':J[0]}).head(10))
    display(pd.read_csv(out/'gates.csv').iloc[256:264])
"""),md("""## Hardware preparation
The helper uses the original 129-qubit chain and Faryad's build_isa and make_estimator. We request 1,024 shots with gate and measurement twirling and TREX readout correction. The logical and compiled circuits are saved in QPY format. Only scaled values enter the circuit."""),
code("""
    if live:
        runner = r.Live()
    print(r.read(out/'circuit.json')['counts'])
    print('Physical qubits in logical order',r.read(out/'design.json')['chain'])
""")]
for group in [[1],[4,3],[7,6,2],[5],[8]]:
    cells.extend([md('## '+('First job and cost check' if group==[1] else 'Collect batches '+', '.join(map(str,group)))),
       code(f"""group = {group}
if live:
    runner.batch(group)
for i in group:
    d = out/f'job{{i}}'
    rec = r.read(d/'record.json')
    print('Job',i,rec['id'],rec['status'],rec['seconds'],'QPU seconds')
    print('IBM timestamps',rec['timestamps'])
    print('Outputs and standard errors',np.load(d/'evs.npy').shape,np.load(d/'std.npy').shape)
    assert rec['ev_sha256']==r.digest(d/'evs.npy')""")])
cells.append(code("""records = [r.read(out/f'job{i}/record.json') for i in range(1,9)]
assert len(set(j['id'] for j in records))==8
print('Total billed QPU seconds',sum(j['seconds'] for j in records))
print('Remaining seconds by key at last collection',{j['key']:j['after']['usage_remaining_seconds'] for j in records})"""))
if __name__=='__main__':
    if sys.argv[1:]!=['--submit']: sys.exit('Explicit --submit required')
    os.environ['RFQ480_LIVE']='yes'
    book=N.new_notebook(cells=cells)
    client=NotebookClient(book,kernel_name='python3',timeout=None,resources={'metadata':{'path':str(ROOT)}})
    with client.setup_kernel():
        for idx,c in enumerate(book.cells):
            try:
                client.execute_cell(c,idx)
            except Exception as exc:
                for o in c.get('outputs',[]):
                    if o.output_type=='error':
                        import re
                        print(o.ename, [re.sub(r'\x1b\[[0-9;]*m','',s).split('\n')[0][:100] for s in o.traceback if 'rfq480.py' in s],flush=True)
                        o.evalue='See local execution log'
                        o.traceback=[]
                log(f'Notebook cell {idx} stopped ({type(exc).__name__}).')
                nb.write(book,path.with_suffix('.partial.ipynb'))
                sys.exit(1)
            nb.write(book,path.with_suffix('.partial.ipynb'))
            print('Finished cell',idx,flush=True)
    path.with_suffix('.partial.ipynb').replace(path)
