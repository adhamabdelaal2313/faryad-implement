"""Export a plain, offline reading copy of the executed notebooks."""
from pathlib import Path
from html import escape
import json,re
ROOT=Path(__file__).resolve().parents[1]
files=sorted((ROOT/'notebooks').glob('RFQ480_0*.ipynb'))
assert len(files)==4
html=['''<!doctype html><html lang="en"><meta charset="utf-8">
<title>RFQ480 | Executed notebooks</title>
<style>
body{font:16px/1.5 Arial,sans-serif;margin:24px auto;max-width:1050px;padding:0 18px;color:#171717}
pre{font:13px/1.45 Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere}
details{padding:8px 10px;border:1px solid #ccc;margin:1em 0}
summary{cursor:pointer} h1{margin-top:2em}h2{font-size:1.2em}
table{border-collapse:collapse;font-size:13px}td,th{padding:4px 8px;border-bottom:1px solid #ddd;text-align:right}
div{overflow:auto}a{color:#164b82} @media print{h1{break-before:page}table{font-size:9px}td,th{padding:3px}div{overflow:visible}}
</style>
<p>RFQ480 &nbsp; | &nbsp; Saved notebook outputs &nbsp; | &nbsp; IBM Fez</p>
<nav><a href="#n1">Hardware</a> &nbsp; <a href="#n2">Verification</a> &nbsp; <a href="#n3">Backtest</a> &nbsp; <a href="#n4">Diagnosis</a></nav>
<p>Expand a cell to see its original Python code. This reading copy runs no code and makes no network requests.</p>''']
for n,f in enumerate(files,1):
    html.append(f'<section id="n{n}">')
    for c in json.loads(f.read_text(encoding='utf8'))['cells']:
        src=''.join(c['source'])
        if c['cell_type']=='markdown':
            for para in src.split('\n\n'):
                tag='h1' if para.startswith('# ') else 'h2' if para.startswith('## ') else 'p'
                html.append(f'<{tag}>{escape(para.lstrip("# "))}</{tag}>')
            continue
        assert c['execution_count'] is not None
        html.append(f'<details><summary>Python cell [{c["execution_count"]}]</summary><pre>{escape(src)}</pre></details>')
        for out in c['outputs']:
            assert out['output_type']!='error'
            data=out.get('data',{})
            raw=''.join(data.get('text/html',[]))
            if '<table' in raw:
                table=raw[raw.index('<table'):raw.index('</table>')+8]
                assert not re.search(r'<script|\bon\w+=',table,re.I)
                html.append('<div>'+table+'</div>')
            else:
                text=''.join(out.get('text',data.get('text/plain','')))
                html.append('<pre>'+escape(text)+'</pre>')
    html.append('</section>')
html.append('</html>')
(ROOT/'experiments/rfq480/notebooks.html').write_text('\n'.join(html),encoding='utf8')
