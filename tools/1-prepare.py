# Step 1. Reads the open 3D models (after tools/0-read-models.py) and sorts each part:
# layer, side, name, the part it comes from, and the distance that blood or a signal travels to each point.
import json, re, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(__file__)); from fibres import fibres; from drawn import draw
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra, connected_components
IN, OUT = sys.argv[1:3]
def load(f): return json.load(open(f'{IN}/{f}.json')), np.load(f'{IN}/{f}.npz')
S = {}      # full name -> dict(layer, v, t, parent)
def side(n): m = re.search(r'\.+([lr])$', n); return m.group(1) if m else ''
def base(n): return re.sub(r'\.+[lr]$', '', n).strip()
def clean(n): return re.sub(r'\s+', ' ', re.sub(r"[()'*]", '', base(n))).strip()
def once(v, t):
    # Some shapes of the model have each face two times, front and back. Then the simplifier removes all of it. Keep the face that looks out.
    if len(t) < 40 or len(t) > 9000: return t
    _, inv = np.unique(np.round(v, 5), axis=0, return_inverse=True); k = np.sort(inv.reshape(-1)[t], 1); _, q, c = np.unique(k, axis=0, return_index=True, return_counts=True)
    if (c == 2).mean() < .9: return t
    a = t[np.sort(q)]; vol = np.einsum('ij,ij->i', v[a[:, 0]], np.cross(v[a[:, 1]], v[a[:, 2]])).sum(); print('two times', len(t), '->', len(a)); return a if vol > 0 else a[:, ::-1]
def put(name, layer, v, t, parent=None):
    if len(t) == 0: return
    t = once(np.asarray(v, float) - np.mean(v, 0), np.asarray(t))
    if name in S: S[name]['t'] = np.vstack([S[name]['t'], t + len(S[name]['v'])]); S[name]['v'] = np.vstack([S[name]['v'], v]); return
    S[name] = dict(layer=layer, v=v.astype('f8'), t=t.astype('i8'), parent=parent)
def swap(n, s): return re.sub(r'\.[lr]$', '.' + s, n)

# ---------- vessels and heart
R, G = load('CardioVascular41'); by = {r['name']: r for r in R}
def meshup(r, by):
    p = r['parent']
    while p and p in by:
        if by[p].get('tris', 0) > 13: return p
        p = by[p]['parent']
    return None
def inside(r, by, g):
    p = r['name']
    while p:
        if p == g: return True
        p = by[p]['parent'] if p in by else None
    return False
HEART = {'Left atrium', 'Right atrium', 'Left ventricle', 'Right ventricle'}
FIX = {'Ascending aorta': 'Left ventricle', 'Aortic arch': 'Ascending aorta', 'Thoracic aorta': 'Aortic arch', 'Abdominal aorta': 'Thoracic aorta',
 'Common iliac artery.l': 'Abdominal aorta', 'Common iliac artery.r': 'Abdominal aorta', 'Median sacral artery': 'Abdominal aorta', 'Left common carotid artery': 'Aortic arch', 'Left subclavian artery': 'Aortic arch',
 'Brachiocephalic trunk': 'Aortic arch', 'Right common carotid artery': 'Brachiocephalic trunk', 'Right subclavian artery': 'Brachiocephalic trunk', 'Femoral artery.l': 'External iliac artery.l', 'Femoral artery.r': 'External iliac artery.r',
 'Left coronary artery': 'Ascending aorta', 'Right coronary artery': 'Ascending aorta', 'Anterior spinal artery.l': 'Vertebral artery.l', 'Anterior spinal artery.r': 'Vertebral artery.r',
 'Anterior cerebral artery.l': 'Internal carotid artery.l', 'Anterior communicating artery': 'Anterior cerebral artery.l', 'Posterior communicating artery.l': 'Internal carotid artery.l', 'Posterior communicating artery.r': 'Internal carotid artery.r',
 'Obturator artery.l': 'Anterior division of internal iliac artery.l', 'Lateral occipital artery.r': 'Posterior cerebral artery.r', 'Pulmonary trunk': 'Right ventricle', 'Left pulmonary artery': 'Bifurcation of pulmonary trunk', 'Right pulmonary artery': 'Bifurcation of pulmonary trunk',
 'Superior vena cava': 'Right atrium', 'Inferior vena cava (thoracic part)': 'Right atrium', 'Coronary sinus': 'Right atrium', 'Hepatic portal vein': 'Hepatic veins', 'Splenic vein': 'Hepatic portal vein', 'Superior mesenteric vein': 'Hepatic portal vein',
 'Femoral vein.l': 'External iliac vein.l', 'Femoral vein.r': 'External iliac vein.r', 'Internal jugular vein.l': 'Left brachiocephalic vein', 'Internal jugular vein.r': 'Right brachiocephalic vein', 'Left subclavian vein': 'Left brachiocephalic vein', 'Right subclavian vein': 'Right brachiocephalic vein',
 'Sigmoid sinus.l': 'Internal jugular vein.l', 'Sigmoid sinus.r': 'Internal jugular vein.r', 'Inferior petrosal sinus.l': 'Internal jugular vein.l', 'Inferior petrosal sinus.r': 'Internal jugular vein.r', 'Basilar venous plexus': 'Inferior petrosal sinus.l', 'Cavernous sinus.l': 'Inferior petrosal sinus.l', 'Confluence': 'Transverse sinus.r',
 'Superior sagittal sinus': 'Transverse sinus.r', 'Straight sinus': 'Transverse sinus.l', 'Inferior sagittal sinus': 'Straight sinus', 'Occipital sinus': 'Transverse sinus.l', 'Superficial dorsal veins of penis': 'External pudendal veins.r',
 'Inferior ophthalmic vein.l': 'Cavernous sinus.l', 'Inferior ophthalmic vein.r': 'Cavernous sinus.r', 'Superior ophthalmic vein.l': 'Cavernous sinus.l', 'Superior ophthalmic vein.r': 'Cavernous sinus.r',
 'Left superior pulmonary vein': 'Left atrium', 'Left inferior pulmonary vein': 'Left atrium', 'Right superior pulmonary vein': 'Left atrium', 'Right inferior pulmonary vein': 'Left atrium'}
RENAME = {'Insular branches of middle cerebral artery M2-segment': 'Insular branches of middle cerebral artery', 'Insular branches of middle cerebral artery M2': 'Insular branches of middle cerebral artery', 'Middle cerebral artery M3 segment': 'Middle cerebral artery, M3 part', 'Middle cerebral artery M3-segment': 'Middle cerebral artery, M3 part', 'Inferior vein of left ventricle //Posterior': 'Posterior vein of left ventricle', 'Superior anorectal artery': 'Superior rectal artery', 'Middle cerebral artery M1-segment': 'Middle cerebral artery', 'Subclavian nerve': 'Nerve to subclavius', 'Inferior subscapular nerve': 'Lower subscapular nerve', 'Superior subscapular nerve': 'Upper subscapular nerve', 'Dorsal scapular nerve': 'Dorsal scapular nerve'}
SKIP = re.compile(r'\?|Intrarenal|papillary|Cross Section|leaflet|striate branches')
for r in R:
    n = r['name']
    if r.get('tris', 0) <= 13: continue
    k = 'Papillary muscles' if 'papillary' in n else next((b for a, b in (('left atrioventricular', 'Mitral valve'), ('right atrioventricular', 'Tricuspid valve'), ('pulmonary valve', 'Pulmonary valve'), ('coronary leaflet', 'Aortic valve')) if a in n and 'leaflet' in n), None)
    if k: put(k, 'organ', G[f"v{r['i']}"], G[f"t{r['i']}"]); continue
    if SKIP.search(n): continue
    v, t = G[f"v{r['i']}"], G[f"t{r['i']}"]
    if n in HEART: put(n, 'organ', v, t); continue
    if inside(r, by, 'Heart.g'): continue
    layer = 'vein' if inside(r, by, 'Venous system.g') else 'artery'
    p = FIX.get(n) or meshup(r, by)
    s = side(n)
    if p and s and side(p) and side(p) != s and swap(p, s) in by: p = swap(p, s)
    put(n, layer, v, t, p)
# The model changes the name axillary to brachial too high. The true place is the lower border of teres major.
for s in 'lr':
    a, b = S['Axillary artery.' + s], S['Brachial artery.' + s]; up = b['v'][b['t']][:, :, 2].mean(1) > 1.31
    a['t'] = np.vstack([a['t'], b['t'][up] + len(a['v'])]); a['v'] = np.vstack([a['v'], b['v']]); b['t'] = b['t'][~up]
    for k in (a, b): u, i = np.unique(k['t'], return_inverse=True); k['v'], k['t'] = k['v'][u], i.reshape(-1, 3)
for n in S: assert not S[n]['parent'] or S[n]['parent'] in S or S[n]['parent'] in HEART, (n, S[n]['parent'])

# The chambers of the heart and the stomach have open cuts in the model. We close them.
from scipy import ndimage as nd
from skimage.measure import marching_cubes
def solid(v, t, h, close, shrink=0, soft=.8):
    lo = v.min(0) - close - 4 * h; sh = np.ceil((v.max(0) + close + 4 * h - lo) / h).astype(int); g = np.zeros(sh, bool); A, B, C = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]; m = int(np.ceil(max(np.linalg.norm(B - A, axis=1).max(), np.linalg.norm(C - A, axis=1).max()) / h * 1.5)) + 1
    for i in range(m + 1):
        for j in range(m + 1 - i): q = np.floor((A + (B - A) * i / m + (C - A) * j / m - lo) / h).astype(int); g[tuple(q.T)] = True
    d = nd.distance_transform_edt(~g) * h; far = d > close; lab, k = nd.label(far); out = lab == lab[0, 0, 0]; body = nd.distance_transform_edt(~out) * h - close      # inside the closed form: positive
    f = nd.gaussian_filter(body.astype('f4'), soft); V, F, _, _ = marching_cubes(f, shrink); return V * h + lo + h / 2, F[:, ::-1]
# The stomach in the model has a large window in front. The winding number says what is inside, also behind the window.
def filled(v, t, h, level=.42):
    keep = os.path.join(IN, f'filled-{len(v)}-{h}.npz')          # slow (minutes), so the result is kept
    if os.path.exists(keep): q = np.load(keep); return q['v'], q['t']
    v = v.astype('f4'); lo = v.min(0) - 4 * h; sh = np.ceil((v.max(0) + 4 * h - lo) / h).astype(int); P = np.stack(np.meshgrid(*[np.arange(k) for k in sh], indexing='ij'), -1).reshape(-1, 3) * h + lo; A, B, C = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]; w = np.zeros(len(P))
    for i in range(0, len(P), 500):
        p = P[i:i + 500, None]; a, b, c = A - p, B - p, C - p; x, y, z = [np.sqrt(np.einsum('ijk,ijk->ij', q, q)) for q in (a, b, c)]
        w[i:i + 500] = np.arctan2(np.einsum('ijk,ijk->ij', a, np.cross(b, c)), x * y * z + np.einsum('ijk,ijk->ij', a, b) * z + np.einsum('ijk,ijk->ij', b, c) * x + np.einsum('ijk,ijk->ij', c, a) * y).sum(1) / (2 * np.pi)
    f = nd.gaussian_filter((w.reshape(sh) > level).astype('f4'), 1.5); V, F, _, _ = marching_cubes(f, .5); np.savez(keep, v=V * h + lo, t=F[:, ::-1]); return V * h + lo, F[:, ::-1]
for n, c in (('Left ventricle', .011), ('Right ventricle', .013), ('Left atrium', .008), ('Right atrium', .011)):
    v, t = solid(S[n]['v'], S[n]['t'], .0012, c, .0022); put(n, 'organ', v, t)

# ---------- nerves, brain, cord
R, G = load('NervousSystem100'); byn = {r['name']: r for r in R}
N = {'Roots of brachial plexus': None, 'Superior trunk of brachial plexus': 'Roots of brachial plexus', 'Middle trunk of brachial plexus': 'Roots of brachial plexus', 'Inferior trunk of brachial plexus': 'Roots of brachial plexus',
 'Posterior cord of brachial plexus': 'Posterior division of superior trunk of brachial plexus', 'Lateral pectoral nerve': 'Anterior division of superior trunk of brachial plexus', 'Musculocutaneous nerve': 'Anterior division of superior trunk of brachial plexus', 'Median nerve': 'Anterior division of superior trunk of brachial plexus',
 'Medial antebrachial cutaneous nerve': 'Anterior division of inferior trunk of brachial plexus', 'Medial brachial cutaneous nerve': 'Anterior division of inferior trunk of brachial plexus', 'Medial pectoral nerve': 'Anterior division of inferior trunk of brachial plexus', 'Ulnar nerve': 'Anterior division of inferior trunk of brachial plexus',
 'Dorsal scapular nerve': 'Roots of brachial plexus', 'Long thoracic nerve': 'Roots of brachial plexus', 'Suprascapular nerve': 'Superior trunk of brachial plexus', 'Subclavian nerve': 'Superior trunk of brachial plexus', 'Sympathetic nerves': 'Sympathetic trunk', 'Ganglia of sympathetic trunk': 'Sympathetic trunk'}
for x in ('Axillary nerve', 'Inferior subscapular nerve', 'Superior subscapular nerve', 'Radial nerve', 'Thoracodorsal nerve'): N[x] = 'Posterior cord of brachial plexus'
LOBE = {k + '.g': k for k in ('Frontal lobe', 'Parietal lobe', 'Temporal lobe', 'Occipital lobe', 'Insula')} | {'Limbic lobe.g': 'Cingulate gyrus'}
SULCI = {'Central sulcus': 'Frontal lobe', 'Circular sulcus of insula': 'Insula', 'Collateral sulcus': 'Temporal lobe', 'Lat_Fis-post': 'Temporal lobe', 'Anterior occipital sulcus*': 'Occipital lobe'}
ONE = {'Hypothalamus', 'Midbrain', 'Pons', 'Medulla oblongata', 'Spinal cord', 'Optic chiasm', 'Tentorium cerebelli', 'Spinal cord'}
BRAIN = {k: k for k in ('Hippocampus', 'Caudate nucleus', 'Putamen', 'Globus pallidus', 'Thalamus', 'Hypothalamus', 'Corpus callosum', 'Fornix', 'Anterior commissure', 'Lateral ventricle', 'Third ventricle', 'Aqueduct of midbrain', 'Fourth ventricle', 'Choroid plexus', 'Red nucleus', 'Superior colliculus', 'Inferior colliculus', 'Midbrain', 'Pons', 'Medulla oblongata', 'Optic chiasm', 'Optic tract', 'Falx cerebri', 'Tentorium cerebelli', 'Septum pellucidum', 'Lateral geniculate body', 'Medial geniculate body', 'Cornea', 'Iris', 'Lens', 'Retina', 'Lacrimal gland', 'Lacrimal sac', 'Nasolacrimal duct', 'Tympanic membrane', 'Auditory tube')} | {'Amygdaloid body': 'Amygdala', 'Mamillary body': 'Mammillary body', 'Tonsil of cerebellum': 'Tonsil of cerebellum', 'White matter of spinal cord': 'Spinal cord', 'Sclera': 'Sclera', 'Olive': 'Medulla oblongata', 'Pyramid of medulla oblongata': 'Medulla oblongata', 'Lacrimal canaliculus': 'Lacrimal sac', 'Ampulla of lacrimal canaliculus': 'Lacrimal sac'}
CNS = {}
for r in R:
    n = r['name']
    if r.get('tris', 0) <= 20 or n == 'Cochlear nerve': continue
    v, t = G[f"v{r['i']}"], G[f"t{r['i']}"]; s = side(n)
    if inside(r, byn, 'Peripheral nervous system.g') and not re.search('root of spinal|Vestibular nerve|Cochlear', n):
        b = base(n); p = meshup(r, byn)
        if b in N: p = N[b] + '.' + s if N[b] else None
        if p and s and side(p) and side(p) != s and swap(p, s) in byn: p = swap(p, s)
        put(n, 'nerve', v, t, p); continue
    if n in BRAIN or base(n) in BRAIN: k = BRAIN.get(n) or BRAIN[base(n)]; put(k + ('.' + s if s and k not in ONE else ''), 'organ', v, t); continue
    if s and inside(r, byn, 'Telencephalon.g'):
        k = next((LOBE[g] for g in LOBE if inside(r, byn, g)), None) or (SULCI.get(base(n), 'Parietal lobe') if inside(r, byn, 'Interlobar sulci.g') else None)
        if k and 'Hippocampus' not in n: m = G[f"k{r['i']}"]; put(k + '.' + s, 'organ', v, t[np.array([m_ != 'Brain-Inner' for m_ in r['mats']])[np.minimum(m, len(r['mats']) - 1)]])   # the inner side of a gyrus cannot be seen
    elif inside(r, byn, 'Cerebellum.g'): put('Cerebellum', 'organ', v, t)

# ---------- lymph nodes, spleen, thymus
R, G = load('LymphoidOrgans100')
for r in R:
    n = r['name']
    if r.get('tris', 0) <= 20 or 'Cross' in n or n == 'Lymph node': continue
    organ = n == 'Spleen' or 'thymus' in n
    put('Thymus' if 'thymus' in n else n, 'organ' if organ else 'lymph', G[f"v{r['i']}"], G[f"t{r['i']}"])

# ---------- bones
R, G = load('SkeletalSystem100')
TOOTH = re.compile('molar|canine|incisor'); DROP = re.compile('^$')
for r in R:
    n = r['name']
    if r.get('tris', 0) < 60 or re.search(r'\.(o|e)\d*[lr]?$|\.[ijgt]$', n) or DROP.search(n): continue
    s = side(n)
    if re.search('Sinus of|cells of', n): put({'Sinus of frontal bone': 'Frontal sinus', 'Sinus of sphenoid bone': 'Sphenoidal sinus'}.get(n, 'Ethmoidal cells' + ('.' + s if s else '')), 'organ', G[f"v{r['i']}"], G[f"t{r['i']}"]); continue
    k = ('Upper teeth' if n.startswith('Upper') else 'Lower teeth') if TOOTH.search(n) else n
    put(k, 'bone', G[f"v{r['i']}"], G[f"t{r['i']}"])

# ---------- the places on the bones where muscles start and end, and the names of the parts of each bone
MUS = json.load(open(sys.argv[3])); bys = {r['name']: r for r in R}; SPOTS = []; JOIN = []; ALSO = {'Common extensor tendon': 'Common extensor', 'Common flexor tendon': 'Common flexor', 'Erector spinae': 'Erector spinae', 'Pectoralis major muscle': 'Pectoralis major', 'Extensor carpi ulnaris': 'Extensor carpi ulnaris', 'Flexor digitorum superficialis': 'Flexor digitorum superficialis', 'Levator ani': 'Pubococcygeus', 'Patellar ligament': 'Patellar ligament', 'Pronator teres': 'Pronator teres', 'Lateral pterygoid muscle': 'Lateral pterygoid', 'Deltoid muscle': 'Deltoid', 'Biceps brachii muscle': 'Biceps', 'Triceps brachii muscle': 'Triceps', 'Biceps femoris muscle': 'Biceps femoris', 'Quadriceps femoris muscle': 'Quadriceps femoris', 'Iliopsoas muscle': 'Iliopsoas', 'Triceps surae muscle': 'Triceps surae', 'Masseter': 'Masseter', 'Adductor pollicis': 'Adductor pollicis', 'Flexor carpi ulnaris': 'Flexor carpi ulnaris'}
# The model's patches are flat and partly below the bone. This finds the bone surface that each patch covers, and uses that surface.
def weld(v, t):
    _, i, j = np.unique(np.round(v, 5), axis=0, return_index=True, return_inverse=True); t = j.reshape(-1)[t]; return v[i].astype('f8'), t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
def finer(v, t, size):
    for _ in range(6):
        e = np.sort(np.stack([t, np.roll(t, -1, 1)], 2).reshape(-1, 2), 1); far = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1) >= size
        if len(t) > 30000 or not far.any(): break
        u, w = np.unique(e, axis=0, return_inverse=True); w = w.reshape(-1); L = np.zeros(len(u), bool); L[w[far]] = True; num = np.full(len(u), -1); num[L] = len(v) + np.arange(L.sum()); v = np.vstack([v, v[u[L]].mean(1)]); m = num[w].reshape(-1, 3); out = []
        for (a, b, c), (x, y, z) in zip(t.tolist(), m.tolist()):
            k = (x >= 0) + (y >= 0) + (z >= 0)
            if k == 0: out.append((a, b, c)); continue
            if k == 3: out += [(a, x, z), (x, b, y), (z, y, c), (x, y, z)]; continue
            while not (x >= 0 and (k == 1 or y >= 0)): a, b, c, x, y, z = b, c, a, y, z, x
            out += [(a, x, c), (x, b, c)] if k == 1 else [(x, b, y), (a, x, y), (a, y, c)]
        t = np.array(out)
    return v, t
def faces(v, t): f = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]); a = np.linalg.norm(f, axis=1); return f, a / 2, f / (a[:, None] + 1e-15)
def hug(v, t, bv, bt, lift=.0007):
    pv, pt = weld(v, t); bv, bt = weld(bv, bt); f, _, _ = faces(bv, bt); bn = np.zeros_like(bv); [np.add.at(bn, bt[:, q], f) for q in range(3)]; lo, hi = pv.min(0) - .008, pv.max(0) + .008; T = bv[bt]; bt = bt[((T.max(1) > lo) & (T.min(1) < hi)).all(1)]
    if len(bt) < 4 or len(pt) < 1: return v, t
    n0 = len(bv); sv, st = finer(bv, bt, .0028); _, pa, pn = faces(pv, pt); rep = np.clip((pa / 4e-7).astype(int), 4, 4000); g = np.random.default_rng(1).random((rep.sum(), 2)); g = np.where(g.sum(1, keepdims=True) > 1, 1 - g, g); q = np.repeat(np.arange(len(pt)), rep); T = pv[pt]; X = T[q, 0] + (T[q, 1] - T[q, 0]) * g[:, :1] + (T[q, 2] - T[q, 0]) * g[:, 1:]; XN = pn[q]
    c = sv[st].mean(1); _, sa, sn = faces(sv, st); d, i = cKDTree(c).query(X); sgn = np.sign(np.average(np.einsum('ij,ij->i', sn[i], XN), weights=1 / (d + .0005))) or 1
    keep = np.zeros(len(st), bool); d, i = cKDTree(X).query(c, k=12); r = X[i] - c[:, None]; h = np.einsum('ijk,ik->ij', r, sn); side = np.sqrt(np.maximum(0, d ** 2 - h ** 2)); ok = (np.einsum('ijk,ik->ij', XN[i], sn) * sgn > .25) & (side < .0014) & (np.abs(h) < .008); keep = ok.any(1)
    if sa[keep].sum() < .45 * pa.sum(): return v, t
    st = st[keep]; f, _, _ = faces(sv, st); n = np.zeros_like(sv); [np.add.at(n, st[:, q], f) for q in range(3)]; n = n / (np.linalg.norm(n, axis=1)[:, None] + 1e-15); use = np.unique(st); num = np.zeros(len(sv), int); num[use] = np.arange(len(use)); return (sv + n * lift)[use], num[st]
# The open model calls some ends by the wrong name. Here is the usual textbook rule: which bones are the origin of these muscles (all other ends are insertions).
ORIGIN = {m: re.compile(x) for m, x in {'Serratus anterior': 'rib', 'Pectoralis minor': 'rib', 'Scalenus anterior': 'Vertebra', 'Scalenus medius': 'Vertebra|Atlas|Axis', 'Scalenus posterior': 'Vertebra', 'Rectus capitis posterior major': 'Axis', 'Rectus capitis posterior minor': 'Atlas', 'Rectus capitis muscles': 'Atlas',
    'Obliquus capitis superior': 'Atlas', 'Obliquus capitis inferior': 'Axis', 'Longus capitis': 'Vertebra', 'Procerus': 'Nasal', 'Nasalis': 'Maxilla', 'Thyrohyoid': 'Thyroid', 'Subclavius': 'rib', 'Adductor pollicis': 'Capitate|metacarpal', 'Pectoralis major': 'rib|sternum|Clavicle', 'Rectus abdominis': 'Hip', 'External abdominal oblique': 'rib',
    'Internal abdominal oblique': 'Hip', 'Latissimus dorsi': 'Hip|rib|Scapula|Vertebra', 'Trapezius': 'Occipital|Vertebra', 'Digastric': 'Temporal', 'Adductor hallucis': 'Cuboid|metatarsal', 'Biceps femoris': 'Hip|Femur'}.items()}
NO_END = {('Frontalis', 'Frontal bone'), ('Procerus', 'Frontal bone'), ('Extensor carpi ulnaris', 'Triquetrum bone'), ('Extensor hallucis longus', 'Proximal phalanx of first finger of foot')}   # these muscles are not fixed to these bones
def end_of(b, kind, bone):
    if (b, bone) in NO_END: return None
    if b == 'Lateral pterygoid' and re.match('Maxilla|Palatine', bone): b = 'Medial pterygoid'
    return b, (('o' if ORIGIN[b].search(bone) else 'e') if b in ORIGIN else kind)
for r in R:
    k = re.search(r'^(.*)\.(o|e)\d*([lr]?)$', r['name'])
    if k and r.get('tris', 0) > 3:
        sd = k[3]; av, at_ = G[f"v{r['i']}"], G[f"t{r['i']}"]
        if sd:   # a patch must be on the side of its name: cut away the other side, or mirror it when all of it is there
            own = av[at_][:, :, 0].mean(1) * (1 if sd == 'l' else -1) > -.0015
            if own.mean() < .1: print('patch on the other side', r['name']); av = av * np.array([-1, 1, 1]); at_ = at_[:, ::-1]
            elif not own.all(): print('patch on two sides', r['name'], round(own.mean(), 2)); at_ = at_[own]
        b = clean(k[1]); b = MUS.get(b) or ALSO.get(b)
        q = bys.get(r['parent']); bn = r['parent'] if q and q.get('tris') else None
        o = re.sub(r'\.[lr]$', '.' + sd, bn) if bn and sd else None   # some left patches name the right bone
        if o and o != bn and bys.get(o, {}).get('tris'): print('other side', bn, o, b); bn, q = o, bys[o]
        kind = k[2]
        if b and bn:
            z = end_of(b, kind, clean(bn))
            if not z: continue
            if z != (b, kind): print('end corrected', b, kind, clean(bn), z)
            b, kind = z
        if b and bn: JOIN.append([b, kind, bn, av[np.unique(at_)].mean(0)])
        v, t = hug(av, at_, G[f"v{q['i']}"], G[f"t{q['i']}"]) if b and bn else (av, at_)
        def patch(at, v, t):
            u, j = np.unique(t, return_inverse=True); put(b + (' origin' if kind == 'o' else ' insertion') + ('@' + at if at else '') + ('.' + sd if sd else ''), 'attach', v[u], j.reshape(-1, 3))
        if b and bn:   # the pieces that are not on this bone (on a membrane or the next rib) show with the muscle, but not with the bone
            bv, bt = weld(G[f"v{q['i']}"], G[f"t{q['i']}"]); far = cKDTree(finer(bv, bt, .003)[0]).query(v[t].mean(1))[0] > .0045
            if (~far).sum() >= 4: patch(clean(bn), v, t[~far])
            if far.sum() >= 4: patch('not on ' + clean(bn), v, t[far])
        elif b: patch('', v, t)
def spots(R, G, to):
    by = {r['name']: r for r in R}
    for r in R:
        n, e = r['name'][:-2], r['name'][-2:]
        if e not in ('.i', '.j') or not r.get('tris') or e == '.j' and n + '.i' in by: continue
        p = by.get(r['parent']); b = by.get(p['parent']) if p else None
        if not b or not b.get('tris'): continue
        v = G[f"v{r['i']}"].astype('f8'); c = [v[:4].mean(0), v[4:].mean(0)]; T = cKDTree(G[f"v{b['i']}"]); d = [T.query(x)[0] for x in c]; c = c if d[0] < d[1] else c[::-1]; q = to(b['name'])
        if q and clean(n) != clean(q): SPOTS.append([re.sub(r'[()\[\]*]', '', n).strip(), q, c[0], (c[1] - c[0]) / (np.linalg.norm(c[1] - c[0]) + 1e-9)])
spots(R, G, lambda b: b if b in S else None)

# ---------- organs. The kidney model has a non-commercial licence, so we draw our own shape.
R, G = load('VisceralSystem100')
ORG = {k: k for k in ('Transverse colon', 'Duodenum', 'Oesophagus', 'Stomach', 'Liver', 'Gallbladder', 'Pancreas', 'Thyroid gland', 'Trachea', 'Inferior lobe of left lung', 'Superior lobe of left lung', 'Inferior lobe of right lung', 'Middle lobe of right lung', 'Superior lobe of right lung',
 'Urinary bladder', 'Tongue', 'Prostate', 'Epiglottis', 'Nasopharynx', 'Oropharynx', 'Laryngopharynx', 'Bile duct', 'Urethra', 'Corpus spongiosum of penis', 'Glans penis', 'Pineal gland', 'Pancreatic duct', 'Greater omentum', 'Lesser omentum')}
# In the model, 'Sigmoid colon' has the shape of the rectum and anal canal, and 'Descending colon' holds the sigmoid colon.
ORG |= {'Sigmoid colon': 'Rectum and anal canal', 'Descending colon': 'Descending and sigmoid colon', 'Ascending colon': 'Caecum and ascending colon', 'Vermiform appendix': 'Appendix', 'Jejunum': 'Jejunum and ileum', 'Left main bronchus': 'Main bronchi', 'Right main bronchus': 'Main bronchi', 'Left superior lobar bronchus': 'Lobar bronchi', 'Left inferior lobar bronchus': 'Lobar bronchi', 'Right superior lobar bronchus': 'Lobar bronchi', 'Right inferior lobar bronchus': 'Lobar bronchi',
 'Soft palate': 'Soft palate', 'Uvula of palate': 'Soft palate', 'Adenohypophysis': 'Pituitary gland', 'Neurohypophysis': 'Pituitary gland', 'Corpus cavernosum of penis': 'Corpora cavernosa'}
for r in R:
    n = r['name']; b = base(n); s = side(n)
    if r.get('tris', 0) < 20: continue
    v, t = G[f"v{r['i']}"], G[f"t{r['i']}"]
    if n == 'Stomach': v, t = filled(v.astype('f8'), t, .0032)
    if 'segmental bronchus' in n: put('Segmental bronchi', 'organ', v, t); continue
    if n in ORG: put(ORG[n], 'organ', v, t)
    elif s and b in ('Parotid gland', 'Submandibular gland', 'Suprarenal gland', 'Ureter', 'Testis', 'Epididymis', 'Ductus deferens', 'Seminal gland', 'Sublingual gland', 'Superior parathyroid gland', 'Inferior parathyroid gland', 'Parotid duct', 'Submandibular duct', 'Renal pelvis', 'Ejaculatory duct'): put(n, 'organ', v, t)
    elif b == 'Kidney':
        lo, hi = v.min(0), v.max(0); c, h = (lo + hi) / 2, (hi - lo) / 2; sg = 1 if s == 'l' else -1; U, W = 28, 20; vv = []; tt = []
        for j in range(W + 1):
            for i in range(U):
                a, p = 2 * np.pi * i / U, np.pi * j / W; x, y, z = np.sin(p) * np.cos(a), np.sin(p) * np.sin(a), np.cos(p)
                d = max(0, -x) * np.exp(-(z / .38) ** 2) * .42
                vv.append(c + np.array([sg * (x + d + .10 * (1 - z * z) - .05 - .13 * z), y * .92, z]) * h)
        for j in range(W):
            for i in range(U):
                a, b2, c2, d2 = j * U + i, j * U + (i + 1) % U, (j + 1) * U + i, (j + 1) * U + (i + 1) % U
                tt += [[a, c2, b2], [b2, c2, d2]]
        tt = np.array(tt); put(n, 'organ', np.array(vv), tt if sg > 0 else tt[:, ::-1])

spots(R, G, lambda b: ORG.get(b) or (b if b in S else None))

# ---------- muscles, with the direction of the fibres
def weld(v, t):
    q = np.round(v * 1e5).astype('i8'); _, i, inv = np.unique(q, axis=0, return_index=True, return_inverse=True); t = inv.reshape(-1)[t]; g = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2]); return v[i], t[g], g
R, G = load('MuscularSystem100')
MUS = json.load(open(sys.argv[3]))
for r in R:
    n = r['name']; b = clean(n)
    if b not in MUS or r.get('tris', 0) < 20: continue
    v, t, g = weld(G[f"v{r['i']}"].astype('f8'), G[f"t{r['i']}"]); ten = np.array([x == 'Tendon' for x in r['mats']] or [False])[np.minimum(G[f"k{r['i']}"][g], max(0, len(r['mats']) - 1))]
    if MUS[b] in ('Iliotibial tract', 'Inguinal ligament', 'Linea alba', 'Calcaneal tendon') or 'retinaculum' in MUS[b] or 'aponeurosis' in MUS[b]: ten[:] = True
    m, w = fibres(b, v, t, ten); k = MUS[b] + ('.' + side(n) if side(n) else '')
    if re.search('abdominal oblique|Transversus abdominis', b): edge = {'E': .072, 'I': .066, 'T': .072}[b[0]] + (.028 * np.clip((1.02 - v[:, 2]) / .08, 0, 1) if b[0] == 'E' else 0); w = np.maximum(w, np.clip((edge - np.abs(v[:, 0])) / .006 + .5, 0, 1) * (v[:, 1] < 0))   # the front part is a flat tendon
    if k in S: o = S[k]; o['m'] = np.vstack([o['m'], m + len(o['v']) * .00137]); o['w'] = np.r_[o['w'], w]
    put(k, 'muscle', v, t); S[k].setdefault('m', m); S[k].setdefault('w', w)
miss = set(MUS) - {clean(r['name']) for r in R}; assert not miss, miss

# ---------- weld points that share a position, so that each tube is one surface
for n, p in S.items():
    if p['layer'] == 'muscle': continue
    q = np.round(p['v'] * 1e5).astype('i8'); _, i, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    t = inv.reshape(-1)[p['t']]; t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    p['v'], p['t'] = p['v'][i], t

# ---------- distance from the heart (or from the brain and cord) along the tubes
cns = np.vstack([S[k]['v'] for k in ('Midbrain', 'Pons', 'Medulla oblongata', 'Spinal cord', 'Frontal lobe.l', 'Frontal lobe.r', 'Optic chiasm')])
def travel(n):
    p = S[n]
    if 'f' in p: return p['f']
    if p['layer'] == 'organ': p['f'] = np.zeros(len(p['v'])); return p['f']
    src = p['parent']; v, t = p['v'], p['t']
    if src: fsrc, vsrc = travel(src), S[src]['v']
    else: vsrc = cns if p['layer'] == 'nerve' else v[np.linalg.norm(v - np.array([0, 0, 1.28]), axis=1).argmin()][None]; fsrc = np.zeros(len(vsrc))
    e = np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); w = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1) + 1e-9
    m = len(v); g = coo_matrix((w, (e[:, 0], e[:, 1])), shape=(m, m)).tocsr(); nc, lab = connected_components(g, directed=False)
    f = np.full(m, np.inf); K = cKDTree(vsrc); d0, i0 = K.query(v); left = set(range(nc)); kd, kf = d0, fsrc[i0]
    while left:
        c = min(left, key=lambda c: kd[lab == c].min()); I = np.where(lab == c)[0]; near = I[kd[I] <= kd[I].min() + .0012]
        best = near[np.argmin(kd[near])]; dist = dijkstra(g, directed=False, indices=near, min_only=True); f[I] = dist[I] + kf[best] + kd[best]; left.discard(c)
        if left:
            K2 = cKDTree(v[I]); d2, i2 = K2.query(v); b = d2 < kd; kd = np.where(b, d2, kd); kf = np.where(b, f[I][i2], kf)
    p['f'] = f; return f
for n in list(S):
    if S[n]['layer'] in ('artery', 'vein', 'nerve'): travel(n)

# ---------- lymph vessels. The model has nodes only, so these tubes are ours: a guide to the route, not a scan.
def line(n, k=40):   # the middle line of a tube
    p = S[n]; f = p['f']; b = np.linspace(f.min(), f.max(), k + 1); out = []
    for a, c in zip(b[:-1], b[1:]):
        m = (f >= a) & (f <= c)
        if m.sum() > 2: out.append(p['v'][m].mean(0))
    return np.array(out)
def smooth(P, step=.004):
    P = np.array(P, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; P = P[np.r_[True, np.diff(d) > 1e-6]]; d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    from scipy.interpolate import PchipInterpolator
    q = np.linspace(0, d[-1], max(6, int(d[-1] / step))); Q = np.stack([PchipInterpolator(d, P[:, i])(q) for i in range(3)], 1)
    for _ in range(3): Q[1:-1] = (Q[:-2] + 2 * Q[1:-1] + Q[2:]) / 4
    return Q
def tube(name, P, r, parent=None, k=7):
    Q = smooth(P); T = np.gradient(Q, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]; u = np.cross(T[0], [.3, .9, .2]); u /= np.linalg.norm(u); V = []; n = len(Q)
    for i in range(n):
        u = u - T[i] * (u @ T[i]); u /= np.linalg.norm(u); w = np.cross(T[i], u)
        for j in range(k): a = 2 * np.pi * j / k; V.append(Q[i] + r * (np.cos(a) * u + np.sin(a) * w))
    F = [];
    for i in range(n - 1):
        for j in range(k): a, b, c, d = i * k + j, i * k + (j + 1) % k, (i + 1) * k + j, (i + 1) * k + (j + 1) % k; F += [[a, b, c], [b, d, c]]
    V += [Q[0], Q[-1]]
    for j in range(k): F += [[n * k, (j + 1) % k, j], [n * k + 1, (n - 1) * k + j, (n - 1) * k + (j + 1) % k]]
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    S[name] = dict(layer='lymph', v=np.array(V), t=np.array(F), parent=parent, f=np.r_[np.repeat(L, k), L[0], L[-1]], own=1)
ctr = lambda n: S[n]['v'].mean(0)
az = line('Azygos vein'); ao = line('Thoracic aorta'); aa = line('Abdominal aorta')
def at(L, z): return L[np.abs(L[:, 2] - z).argmin()]
VERT = lambda n: S[{'C1': 'Atlas (C1)', 'C2': 'Axis (C2)'}.get(n, 'Vertebra ' + n)]['v']
z = lambda n: VERT(n).mean(0)[2]
front = lambda n: np.array([0, VERT(n)[:, 1].min(), z(n)])
ven = {s: (line('Internal jugular vein.' + s)[0] + np.array([(.004 if s == 'l' else -.004), -.001, .003])) for s in 'lr'}
cc = np.array([-.006, at(aa, z('L1'))[1] + .009, z('L1') - .006])
S_ = lambda n: [ (at(az, z(n))[0] + at(ao, z(n))[0]) / 2 if z(n) < z('T5') else .0, front(n)[1] - .003, z(n)]
duct = [cc + [0, 0, .004], [-.004, cc[1] , z('T12')], S_('T11'), S_('T9'), S_('T7'), S_('T6'), [.008, front('T5')[1] - .003, z('T5')], [.013, front('T3')[1] - .004, z('T3')], [.017, front('T1')[1] - .006, z('T1')], [ven['l'][0] * .62, front('C7')[1] - .010, max(z('C7'), ven['l'][2] + .012)], [ven['l'][0] * .9, ven['l'][1] + .006, ven['l'][2] + .010], ven['l']]
tube('Thoracic duct', duct[::-1], .0016)
S['Cisterna chyli'] = None; tube('Cisterna chyli', [cc + [0, 0, .006], cc, cc - [0, 0, .014], cc - [0, 0, .024]], .0030, 'Thoracic duct', 10)
tube('Intestinal lymph trunk', [cc - [0, 0, .018], cc + [.006, -.012, -.022], ctr('Central superior mesenteric nodes')], .0013, 'Cisterna chyli')
for s, sg in (('l', 1), ('r', -1)):
    nm = {'l': 'Left', 'r': 'Right'}[s]
    tube(f'Lumbar lymph trunk.{s}', [cc - [0, 0, .021], [sg * .013 + aa[:, 0].mean() * .6, cc[1] + .001, z('L2') - .008], [sg * .019 + aa[:, 0].mean() * .6, at(aa, z('L3'))[1] + .008, z('L3')], [sg * .021 + aa[:, 0].mean() * .6, at(aa, z('L4'))[1] + .004, z('L4')]], .0013, 'Cisterna chyli')
    ap, ce, la, br, cu = (ctr(k + '.' + s) for k in ('Apical axillary nodes', 'Central axillary nodes', 'Lateral axillary nodes', 'Brachial nodes', 'Cubital nodes'))
    top = 'Thoracic duct' if s == 'l' else None; end = np.array(duct[-2], float) if s == 'l' else None
    if s == 'r': tube('Right lymphatic duct', [ven['r'], ven['r'] + [-.003, .005, .009], ven['r'] + [-.006, .008, .017]], .0016); top = 'Right lymphatic duct'; end = ven['r'] + np.array([-.005, .007, .014])
    tube(f'Subclavian lymph trunk.{s}', [end, end + [sg * .012, .0, -.002], ap], .0014, top)
    sub = f'Subclavian lymph trunk.{s}'
    tube(f'Axillary lymph vessels.{s}', [ap, ce, la], .0013, sub)
    bas = line('Basilic vein.' + s, 30); cep = line('Cephalic vein.' + s, 44); off = np.array([sg * -.004, -.003, 0])
    tube(f'Medial superficial lymph vessels.{s}', [la] + [q + off for q in bas if q[2] < la[2] - .02], .0011, f'Axillary lymph vessels.{s}')
    tube(f'Lateral superficial lymph vessels.{s}', [ap] + [q + [sg * .004, -.003, 0] for q in cep if q[2] < ap[2] - .01], .0011, sub)
# ---------- nerves, vessels, female organs, small muscles and the inner ear, that the model does not have
# ---------- joints: ligaments, discs, menisci, capsules
R, G = load('Joints100')
NOJ = re.compile(r'Triradiate|Frenula|^Pubic symphysis'); JN = {'Anterior meniscotibial ligament Lateral meniscus': 'Anterior root of lateral meniscus', 'Anterior meniscotibial ligament Medial meniscus': 'Anterior root of medial meniscus', 'Posterior meniscotibial ligament Lateral meniscus': 'Posterior root of lateral meniscus', 'Posterior meniscotibial ligament Medial meniscus': 'Posterior root of medial meniscus'}
for r in R:
    if r.get('tris', 0) <= 13 or NOJ.search(r['name']): continue
    n = clean(r['name']); n = 'Nucleus pulposus' if n.startswith('Nucleus pulposus') else JN.get(n, n); s_ = side(r['name']); put(n + ('.' + s_ if s_ else ''), 'joint', G[f"v{r['i']}"], G[f"t{r['i']}"])
if os.environ.get('KEEP'): import pickle; pickle.dump(S, open(OUT + '/S.pkl', 'wb'))
h_ = S['Hypothalamus']; h_['t'] = h_['t'][(h_['v'][h_['t']][:, :, 2] > 1.55).all(1)]; k_ = np.unique(h_['t']); m_ = np.zeros(len(h_['v']), int); m_[k_] = np.arange(len(k_)); h_['v'] = h_['v'][k_]; h_['t'] = m_[h_['t']]      # the model has a loose piece of it in the abdomen
draw(S, tube, line, z, fibres, lambda n: clean(n) + ('.' + side(n) if side(n) else ''))
S = {k: v for k, v in S.items() if v}
from fascia import fascia; fascia(S, put, load, clean, side, lambda n: clean(n) + ('.' + side(n) if side(n) else ''))

# ---------- the right side is a mirror of the left side for most parts. Then the file keeps only the left.
twin = {}
for n, p in S.items():
    q = S.get(n[:-2] + '.l') if n.endswith('.r') else None
    if q and len(q['v']) > 3 and abs(len(q['v']) - len(p['v'])) < .02 * len(p['v']) + 3:
        a = q['v'] * [-1, 1, 1]
        if cKDTree(a).query(p['v'])[0].max() < .0015 and cKDTree(p['v']).query(a)[0].max() < .0015: twin[n] = n[:-2] + '.l'
print('mirrors', len(twin))
# ---------- hollow places (between the folds of the brain, under a ridge of bone) are darker. w: 0.5 flat, 1 deep.
def hollow(v, n):
    lo = np.floor(v / .0014).astype('i8'); u = np.unique(lo, axis=0, return_index=True)[1]; P = v[u]; k = min(40, len(P)); d, j = cKDTree(P).query(v, k=k, workers=-1); e = P[j] - v[:, None]; ok = (d < .010) & (d > 1e-5)
    c = (np.einsum('ijk,ik->ij', e, n) / np.maximum(d, 1e-6) * ok).sum(1) / np.maximum(ok.sum(1), 1); return np.clip(.5 + c * 1.1, 0, 1)
# ---------- write
meta, geo = [], {}
A2 = lambda v, t: np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1).sum() / 2
V6 = lambda v, t: abs(np.einsum('ij,ij->i', v[t[:, 0]], np.cross(v[t[:, 1]], v[t[:, 2]])).sum() / 6)
def finer(v, t):      # some models are made of few, large triangles. This makes them round (Loop subdivision).
    import trimesh
    try:
        w, q = trimesh.remesh.subdivide_loop(v, t, 1); m = np.vstack([v, (v[t] + v[np.roll(t, -1, 1)]).reshape(-1, 3) / 2]); near, at = cKDTree(m).query(np.nan_to_num(w, nan=9)); e = np.median(np.linalg.norm(v[t[:, 0]] - v[t[:, 1]], axis=1))
        bad = near > .6 * e; w[bad] = m[at[bad]]; return w, q      # a point that jumps away goes back to the old surface
    except Exception:
        v, t = trimesh.remesh.subdivide(v, t); v, t = np.array(v), np.array(t); E = np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1); E, c = np.unique(E, axis=0, return_counts=True); fixed = np.unique(E[c == 1])
        for _ in range(2):      # each point moves half way to the middle of its neighbours. The open edge stays.
            a = np.zeros_like(v); n = np.zeros(len(v)); [(np.add.at(a, E[:, k], v[E[:, 1 - k]]), np.add.at(n, E[:, k], 1)) for k in (0, 1)]; w = np.where(n[:, None] > 0, (v + a / np.maximum(n, 1)[:, None]) / 2, v); w[fixed] = v[fixed]; v = w
        return v, t
def rough(v, t):      # the mean angle between two triangles that touch
    a = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]); a /= np.linalg.norm(a, axis=1)[:, None] + 1e-20; E = np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1); f = np.tile(np.arange(len(t)), 3); o = np.lexsort((E[:, 1], E[:, 0])); E, f = E[o], f[o]; k = (E[1:] == E[:-1]).all(1); L = np.linalg.norm(v[E[1:][k][:, 0]] - v[E[1:][k][:, 1]], axis=1); return float((np.degrees(np.arccos(np.clip((a[f[1:][k]] * a[f[:-1][k]]).sum(1), -1, 1))) * L).sum() / max(L.sum(), 1e-12))
for n, p in S.items():
    if p['layer'] not in ('bone', 'organ', 'joint') or p.get('f') is not None or len(p['t']) > 2400 or n in twin: continue
    v0, t0 = p['v'], p['t']; u, inv = np.unique(np.round(np.asarray(v0, float), 6), axis=0, return_inverse=True); q = inv.reshape(-1)[t0]; q = q[(q[:, 0] != q[:, 1]) & (q[:, 1] != q[:, 2]) & (q[:, 0] != q[:, 2])]
    w, q = np.unique(q, return_inverse=True); q = q.reshape(-1, 3); u = u[w]
    for _ in range(2 if len(q) < 700 else 1):
        if len(q) and rough(u, q) > 9: u, q = finer(u, q)
    if len(q) > len(t0): p['v'], p['t'] = np.asarray(u, float), np.asarray(q, int); p.pop('f', None); p.pop('m', None); print('finer', n, len(t0), len(q), end='; ')
order = ['artery', 'vein', 'nerve', 'lymph', 'bone', 'organ', 'muscle', 'joint', 'fascia', 'bursa', 'skin', 'attach']; names = sorted(S, key=lambda n: (order.index(S[n]['layer']), n)); idx = {n: i for i, n in enumerate(names)}
for n in names:
    p = S[n]; v, t = p['v'], p['t']; b = clean(n); b = RENAME.get(b, b); s = side(n); f = p.get('f'); i = idx[n]
    nr = np.zeros_like(v); fn = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    for k in range(3): np.add.at(nr, t[:, k], fn)
    nr /= np.linalg.norm(nr, axis=1)[:, None] + 1e-20
    if V6(v, t) and np.einsum('ij,ij->i', v[t[:, 0]] - v.mean(0), np.cross(v[t[:, 1]] - v.mean(0), v[t[:, 2]] - v.mean(0))).sum() < 0: t = t[:, ::-1]; nr = -nr
    mid = v[np.abs(f - np.median(f)).argmin()] if f is not None and np.isfinite(f).all() else v[np.linalg.norm(v - v.mean(0), axis=1).argmin()]
    if p['layer'] in ('bone', 'organ') and n not in twin: p['w'] = hollow(v, nr)
    ml = twin.get(n); mf = float(np.median(f) - np.median(S[ml]['f'])) if ml and f is not None and p['layer'] in ('artery', 'vein', 'nerve', 'lymph') else 0
    if ml: q = S[ml]; mid = mid if f is None else p['v'][cKDTree(p['v']).query(mid)[1]]
    meta.append(dict(mi=idx[ml] if ml else -1, mf=round(mf, 5), n=b, s=s, layer=p['layer'], p=idx.get(p['parent'], -1) if p['parent'] else -1, own=p.get('own', 0), r=round(float(2 * V6(v, t) / max(A2(v, t), 1e-9)), 5), a=[round(float(x), 4) for x in mid], lo=[round(float(x), 4) for x in v.min(0)], hi=[round(float(x), 4) for x in v.max(0)]))
    geo[f'v{i}'] = v.astype('f4'); geo[f'n{i}'] = nr.astype('f4'); geo[f't{i}'] = t.astype('u4'); geo[f'f{i}'] = (p['w'] if 'w' in p else f if f is not None else np.zeros(len(v))).astype('f4'); geo[f'm{i}'] = p.get('m', np.zeros((len(v), 2))).astype('f4')
json.dump(meta, open(OUT + '/meta.json', 'w'))
o = []
# Names that say the same as the part itself, or that the model writes with an error.
SAME = {'Atlas', 'Rib', 'Vertebra', 'Lobe of lung', 'Cervical vertebra', 'Thoracic vertebra', 'Cerebral surface of greater wing', 'Posterior part of liver', 'Left part of liver', 'Right part of liver'}; SPELL = {'Lateral supracondylar line': 'Medial supracondylar line', 'Medial supracondylar line': 'Lateral supracondylar line', 'Lateral lip of linea apera': 'Lateral lip of linea aspera', 'Medial lip of linea apera': 'Medial lip of linea aspera', 'Supercilliary arch': 'Superciliary arch', 'Pars tubelaris of hypophysis': 'Pars tuberalis of hypophysis', 'Genion': 'Genial point'}
for n, b, c, d in SPOTS:
    n = SPELL.get(n, n)
    if n in SAME: continue
    if b.endswith('.r') and b[:-2] + '.l' in idx: b = b[:-2] + '.l'; c = c * [-1, 1, 1]; d = d * [-1, 1, 1]
    o.append([n, idx[b], [round(float(x), 4) for x in c], [round(float(x), 2) for x in d]])
j = {}; [j.setdefault((m, k, idx[b]), [round(float(x), 3) for x in c]) for m, k, b, c in JOIN if b in idx and not b.endswith('.r')]
json.dump({'places': o, 'joins': [[*k, v] for k, v in j.items()]}, open(os.path.join(os.path.dirname(__file__), '../data/spots.json'), 'w'), separators=(',', ':'), ensure_ascii=False); print(len(o), 'named places')
with open(OUT + '/prep.bin', 'wb') as F:
    L = []
    for i in range(len(names)):
        L.append([len(geo[f'v{i}']), len(geo[f't{i}'])])
        for k in 'vnfmt': F.write(geo[f'{k}{i}'].tobytes())
json.dump(L, open(OUT + '/sizes.json', 'w'))
from collections import Counter
print(len(names), Counter(m['layer'] for m in meta)); print({l: sum(L[i][1] for i, m in enumerate(meta) if m['layer'] == l) for l in order}, 'max travel', max(geo[f'f{i}'].max() for i in range(len(names))))
