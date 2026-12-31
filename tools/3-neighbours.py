# Step 3. Measures which parts lie beside each vessel, nerve and node in the model (closer than 7 mm). Writes data/near.json
import json, sys, numpy as np
from scipy.spatial import cKDTree
D = sys.argv[1]; meta = json.load(open(D + '/meta.json')); L = json.load(open(D + '/sizes.json')); raw = np.memmap(D + '/prep.bin', 'u1'); o = 0; P = []
for nv, nt in L: P.append(np.frombuffer(raw[o:o + nv * 12].tobytes(), 'f4').reshape(-1, 3)); o += nv * 36 + nt * 12
rng = np.random.default_rng(1)
pts = np.vstack([p[rng.permutation(len(p))[:6000]] for p in P]); own = np.concatenate([np.full(min(len(p), 6000), i) for i, p in enumerate(P)]); ok = np.array([meta[i]['layer'] not in ('attach', 'joint', 'fascia', 'bursa', 'skin') for i in own]); pts, own = pts[ok], own[ok]; T = cKDTree(pts); out = {}
fam = lambda i: {i, meta[i]['p']} | {j for j, m in enumerate(meta) if m['p'] == i}
for i, m in enumerate(meta):
    if m['layer'] not in ('artery', 'vein', 'nerve', 'lymph'): continue
    q = P[i][rng.permutation(len(P[i]))[:250]]; hit = {}
    for a in T.query_ball_point(q, .007):
        for k in set(own[a]): hit[k] = hit.get(k, 0) + 1
    F = fam(i); r = sorted(((c / len(q), int(k)) for k, c in hit.items() if k not in F), reverse=True); keep = []; cnt = {}
    for c, k in r:
        l = meta[k]['layer']
        if c < .12 or cnt.get(l, 0) >= 3 or len(keep) > 7: continue
        if meta[k]['s'] and m['s'] and meta[k]['s'] != m['s']: continue
        cnt[l] = cnt.get(l, 0) + 1; keep.append(k)
    if keep: out[i] = keep
json.dump(out, open('data/near.json', 'w'), separators=(',', ':')); print(len(out), 'parts have neighbours')
for n in ('Brachial artery', 'Median nerve', 'Femoral artery', 'Radial nerve'):
    i = next(i for i, m in enumerate(meta) if m['n'] == n and m['s'] == 'l'); print(n, [meta[k]['n'] for k in out.get(i, [])])
