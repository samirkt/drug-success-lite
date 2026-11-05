"""Minimal local UI: enter a drug and a disease, click Predict.

    .venv/bin/python app.py            # then open http://127.0.0.1:8765
"""
import html
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs

from txgnn_infer import LABEL, Predictor

HOST, PORT = '127.0.0.1', int(os.environ.get('PORT', 8765))

PAGE = """<!doctype html><meta charset=utf-8><title>TxGNN predict</title>
<style>
body{{font:16px system-ui;max-width:640px;margin:2rem auto;padding:0 1rem}}
input{{width:100%;padding:.5rem;margin:.25rem 0 1rem;box-sizing:border-box}}
button{{padding:.5rem 1.25rem}} .err{{color:#b00020}} .box{{border:1px solid #ccc;padding:1rem;margin-top:1.5rem}}
.big{{font-size:1.4rem}} .note{{color:#555;font-size:.9rem}}
</style>
<h2>TxGNN drug &rarr; disease</h2>
<form method=post>
<label>Drug (exact name or DrugBank id)<input name=drug value="{drug}" required></label>
<label>Disease (exact name or TxGNN disease id)<input name=disease value="{disease}" required></label>
<button>Predict</button>
</form>
{result}
<p class=note>{label}</p>"""


def esc(x):
    return html.escape(str(x))


def node_error(kind, n):
    if n['status'] == 'unmapped':
        msg = '<b>%s not found:</b> "%s" matches no %s node in the TxGNN graph.' % (kind, esc(n['input']), kind.lower())
        if n['suggestions']:
            msg += ' Closest names (suggestions only, not used): ' + '; '.join(
                '%s (%s)' % (esc(s['name']), esc(s['id'])) for s in n['suggestions'])
        return '<p class=err>%s</p>' % msg
    if n['status'] == 'ambiguous':
        return '<p class=err><b>%s is ambiguous:</b> %s. Re-enter using the id.</p>' % (
            kind, '; '.join('%s (%s)' % (esc(c['name']), esc(c['id'])) for c in n['candidates']))
    return ''


def render(res):
    if res['status'] != 'ok':
        return '<div class=box>%s%s</div>' % (node_error('Drug', res['drug']), node_error('Disease', res['disease']))
    known = ' This pair is already an indication edge in the knowledge graph.' if res['known_indication_in_graph'] else ''
    return ('<div class=box><div>Drug: <b>%s</b> (%s)<br>Disease: <b>%s</b> (%s)</div>'
            '<p class=big>TxGNN model score: <b>%.3f</b> <span class=note>(sigmoid %.4f)</span><br>Rank: <b>%d</b> of %d drugs for this disease</p>'
            '<p class=note>Rank 1 = highest score among all drugs scored against this disease.%s</p></div>') % (
        esc(res['drug']['name']), esc(res['drug']['id']), esc(res['disease']['name']), esc(res['disease']['id']),
        res['score'], res['sigmoid'], res['rank'], res['n_drugs'], known)


class Handler(BaseHTTPRequestHandler):
    def reply(self, drug='', disease='', result=''):
        body = PAGE.format(drug=esc(drug), disease=esc(disease), result=result, label=esc(LABEL)).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.reply()

    def do_POST(self):
        form = parse_qs(self.rfile.read(int(self.headers.get('Content-Length', 0))).decode())
        drug, disease = form.get('drug', [''])[0], form.get('disease', [''])[0]
        self.reply(drug, disease, render(PREDICTOR.predict(drug, disease)))


if __name__ == '__main__':
    print('Loading TxGNN (CPU)... first start takes a few minutes', flush=True)
    PREDICTOR = Predictor()
    print('Node mapping check vs checkpoint bundle:', PREDICTOR.mapping_check)
    print('Ready: http://%s:%d' % (HOST, PORT), flush=True)
    try:
        HTTPServer((HOST, PORT), Handler).serve_forever()
    except KeyboardInterrupt:
        sys.exit(0)
