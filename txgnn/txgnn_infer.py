"""CPU inference wrapper around the official TxGNN pretrained checkpoint.

Scoring mirrors get_scores_disease() in TxGNN's utils.py: for one disease, score
every drug node through the ('disease', 'rev_indication', 'drug') relation and
rank the queried drug among all drugs.
"""
import argparse
import difflib
import json
import os
import pickle
import sys
from functools import lru_cache

os.environ.setdefault('DGLBACKEND', 'pytorch')
HERE = os.path.dirname(os.path.abspath(__file__))

import dgl
import torch

from txgnn import TxData, TxGNN

SPLIT, SEED = 'full_graph', 1
RELATION = 'rev_indication'
LABEL = ('TxGNN model score: the raw indication-relation (DistMult) output, unbounded, higher = ranked higher; '
         'the sigmoid is shown for reference. This is a model score, NOT a probability of approval or clinical efficacy.')


class Predictor:
    def __init__(self, data_dir=None, ckpt_dir=None):
        data_dir = data_dir or os.path.join(HERE, 'data')
        ckpt_dir = ckpt_dir or os.path.join(HERE, 'model_ckpt')
        torch.set_num_threads(max(1, os.cpu_count() or 1))
        tx_data = TxData(data_folder_path=data_dir)
        tx_data.prepare_split(split=SPLIT, seed=SEED)
        self.tx = TxGNN(data=tx_data, weight_bias_track=False, device='cpu')
        self.tx.load_pretrained(ckpt_dir)
        self.model = self.tx.model.eval()
        self.G = self.tx.G.to('cpu')

        maps = tx_data.retrieve_id_mapping()
        self.idx2id = {'drug': maps['idx2id_drug'], 'disease': maps['idx2id_disease']}
        self.id2name = {'drug': maps['id2name_drug'], 'disease': maps['id2name_disease']}
        self.check_against_explorer(ckpt_dir)

        # exact lookup tables: node id / lower-cased name -> [node idx]
        self.lookup = {}
        for kind in ('drug', 'disease'):
            table = {}
            for idx, nid in self.idx2id[kind].items():
                name = self.id2name[kind].get(nid, '')
                for key in (str(nid).lower(), str(name).lower()):
                    if key:
                        table.setdefault(key, set()).add(int(idx))
            self.lookup[kind] = table
        self.drug_idxs = self.G.nodes('drug').numpy()

        # known indication edges in the graph the model sees
        src, dst = self.G.edges(etype=('disease', 'rev_indication', 'drug'))
        self.known = set(zip(src.tolist(), dst.tolist()))

    def check_against_explorer(self, ckpt_dir):
        """The bundled Explorer name_mapping.pkl must agree with our node indices."""
        path = os.path.join(ckpt_dir, 'name_mapping.pkl')
        if not os.path.exists(path):
            self.mapping_check = 'skipped (name_mapping.pkl not found)'
            return
        with open(path, 'rb') as f:
            ref = pickle.load(f)
        bad = 0
        for kind in ('drug', 'disease'):
            theirs = ref['idx2id_' + kind]
            bad += sum(1 for i, nid in theirs.items()
                       if str(self.idx2id[kind].get(i)) != str(nid))
        self.mapping_check = 'ok' if bad == 0 else '%d index mismatches vs Explorer mapping' % bad
        if bad:
            print('WARNING: node index mapping differs from the checkpoint bundle: ' + self.mapping_check,
                  file=sys.stderr)

    def resolve(self, text, kind):
        """Exact id or exact (case-insensitive) name -> node. No fuzzy substitution."""
        key = (text or '').strip().lower()
        hits = sorted(self.lookup[kind].get(key, ()))
        if len(hits) == 1:
            return {'status': 'ok', 'idx': hits[0], **self.describe(hits[0], kind)}
        if hits:
            return {'status': 'ambiguous', 'input': text,
                    'candidates': [self.describe(i, kind) for i in hits]}
        close = difflib.get_close_matches(key, list(self.lookup[kind]), n=5, cutoff=0.6)
        sugg = []
        for c in close:
            for i in sorted(self.lookup[kind][c]):
                d = self.describe(i, kind)
                if d not in sugg:
                    sugg.append(d)
        return {'status': 'unmapped', 'input': text, 'suggestions': sugg[:5]}

    def describe(self, idx, kind):
        nid = self.idx2id[kind][idx]
        return {'id': str(nid), 'name': self.id2name[kind].get(nid, '')}

    @lru_cache(maxsize=64)
    def disease_scores(self, disease_idx):
        n = len(self.drug_idxs)
        src = torch.full((n,), disease_idx, dtype=torch.int64)
        dst = torch.as_tensor(self.drug_idxs, dtype=torch.int64)
        g_eval = dgl.heterograph({('disease', RELATION, 'drug'): (src, dst)},
                                 num_nodes_dict={t: self.G.number_of_nodes(t) for t in self.G.ntypes})
        with torch.no_grad():
            _, scores, _, _ = self.model(self.G, g_eval)
        return scores[('disease', RELATION, 'drug')].reshape(-1).numpy()

    def predict(self, drug_text, disease_text):
        drug = self.resolve(drug_text, 'drug')
        disease = self.resolve(disease_text, 'disease')
        out = {'label': LABEL, 'drug': drug, 'disease': disease}
        if drug['status'] != 'ok' or disease['status'] != 'ok':
            out['status'] = 'error'
            return out
        scores = self.disease_scores(disease['idx'])
        pos = int((self.drug_idxs == drug['idx']).nonzero()[0][0])
        score = float(scores[pos])
        out.update(status='ok', score=score, sigmoid=float(torch.sigmoid(torch.tensor(score))),
                   rank=int((scores > score).sum()) + 1,
                   n_drugs=len(scores),
                   known_indication_in_graph=(disease['idx'], drug['idx']) in self.known)
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--drug', required=True)
    ap.add_argument('--disease', required=True)
    args = ap.parse_args()
    predictor = Predictor()
    result = predictor.predict(args.drug, args.disease)
    result['node_mapping_check'] = predictor.mapping_check
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
