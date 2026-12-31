# Fascia, bursae, tendon sheaths and the skin. Most come from the open model. The deep layers that it does not have
# (neck, rectus sheath, renal, pelvis, perineum) are wrapped here round the parts that they hold: a guide, not a scan (own = 1).
import re, numpy as np
from scipy import ndimage as nd
from scipy.spatial import ConvexHull, cKDTree
from skimage.measure import marching_cubes
from drawn import Names
A = np.array
RENAME = {'Superficial investing cervical fascia': 'Investing cervical fascia', 'Iliopectineal bursa': 'Iliopsoas bursa', 'Subcutaneous prepatellar bursa': 'Prepatellar bursa', 'Subfacial prepatellar bursa': 'Prepatellar bursa', 'Subtendinous prepatellar bursa': 'Prepatellar bursa', 'Popliteal fascia': 'Popliteal fascia',
 'Tendon sheath - abd. pollicis longus - ext. pollicis brevis': 'First dorsal wrist sheath', 'Tendon sheath of extensors carpi radialis': 'Second dorsal wrist sheath', 'Tendon sheath of extensor pollicis longus': 'Third dorsal wrist sheath', 'Tendon sheath of extensor digitorum and extensor indicis': 'Fourth dorsal wrist sheath', 'Tendon sheath of extensor digiti minimi manus': 'Fifth dorsal wrist sheath', 'Tendon sheath of extensor carpi ulnaris': 'Sixth dorsal wrist sheath',
 'Common flexor tendon sheath': 'Ulnar bursa', 'Tendon sheath of flexor pollicis longus': 'Radial bursa', 'Cruciform part of fibrous sheath of digit of hand': 'Fibrous sheaths of fingers', 'Synovial sheaths of digits of hand': 'Synovial sheaths of fingers', 'Common tendon sheath of fibularis muscles': 'Common fibular tendon sheath', 'Plantar tendon sheath of fibularis longus muscle': 'Plantar sheath of fibularis longus', 'Tendon sheath of tibialis posterior muscle': 'Sheath of tibialis posterior',
 'Inferior subtendinous bursa of biceps femoris muscle': 'Lower bursa of biceps femoris', 'Superior bursa of biceps femoris muscle': 'Upper bursa of biceps femoris', 'Lateral subtendinous bursa of gastrocnemius muscle': 'Lateral bursa of gastrocnemius', 'Medial subtendinous bursa of gastrocnemius muscle': 'Medial bursa of gastrocnemius', 'Intermuscular gluteal bursae': 'Gluteal bursae between muscles', 'Subtendinous calcaneal bursa': 'Retrocalcaneal bursa'}
def outer(v, t, h=.004):
    """The skin of the model is many closed shells side by side. Keep only the faces that the outside air touches, so that no seams show."""
    from scipy import ndimage as nd
    p = v[t]; m = np.ceil(np.linalg.norm(p - np.roll(p, 1, 1), axis=2).max(1) / (h * .5)).astype(int).clip(1, 60); lo = v.min(0) - 6 * h; g = np.zeros(np.ceil((v.max(0) - lo) / h).astype(int) + 8, bool); ix = lambda q: tuple(((q - lo) / h).astype(int).T)
    for k in np.unique(m):
        a = [(i / k, j / k) for i in range(k + 1) for j in range(k + 1 - i)]
        for x, y in a: q = p[m == k]; g[ix(q[:, 0] * x + q[:, 1] * y + q[:, 2] * (1 - x - y))] = 1
    lab, _ = nd.label(~nd.binary_closing(np.pad(g, 8), iterations=4)[8:-8, 8:-8, 8:-8]); air = nd.binary_dilation(lab == lab[0, 0, 0], iterations=5, mask=~g)
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]); n /= np.linalg.norm(n, axis=1)[:, None] + 1e-15; c = p.mean(1)
    hit = lambda s: np.max([air[ix(c + n * s * d)] for d in (.006, .008, .010)], 0) > 0
    f, b = hit(1), hit(-1); print('skin: outward', int(f.sum()), 'inward', int(b.sum()), 'both', int((f & b).sum()), 'of', len(t)); t = t[f if f.sum() > b.sum() else b]
    u, i = np.unique(t, return_inverse=True); return v[u], i.reshape(-1, 3)


def nm(n):
    n = RENAME.get(n, n); n = re.sub(r'^Tendon sheath of ', 'Sheath of ', n); n = re.sub(r'^Subtendinous bursa of ', 'Bursa under ', n); return re.sub(r' muscle$| brachii muscle$', '', n)

def section(p, o, n):       # where a flat plane cuts a part: points on the cut
    v, t = p['v'], p['t']; d = (v - o) @ n; e = np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); a, b = d[e[:, 0]], d[e[:, 1]]; k = (a < 0) != (b < 0); e, a, b = e[k], a[k], b[k]
    return v[e[:, 0]] + (v[e[:, 1]] - v[e[:, 0]]) * (a / (a - b))[:, None]

def fascia(S0, put, load, clean, side, key):
    R, G = load('MuscularSystem100'); have = set(S0)
    for r in R:
        if r.get('tris', 0) <= 13 or r['type'] != 'MESH': continue
        c = clean(r['name'])
        if not re.search(r'fascia|septum of|septum$|bursa|sheath|Epicranial aponeurosis|patellar retinaculum', c, re.I) or c in ('Tensor fasciae latae', 'Transversalis fascia') and c != 'Transversalis fascia': continue
        s = side(r['name']); n = nm(c) + ('.' + s if s else ''); lay = 'bursa' if re.search('bursa|sheath', n, re.I) else 'fascia'
        if n in have: print('fascia name is used:', n); continue
        put(n, lay, G[f"v{r['i']}"], G[f"t{r['i']}"])
    R, G = load('VisceralSystem100')
    for r in R:
        if r['name'] == 'Pleura': split(put, 'Pleura', G[f"v{r['i']}"], G[f"t{r['i']}"])
    R, G = load('Regions'); skin = [r for r in R if r['type'] == 'MESH' and r.get('tris', 0) > 13]
    V = []; T = []; k = 0
    for r in skin: v, t = G[f"v{r['i']}"], G[f"t{r['i']}"]; V.append(v); T.append(t + k); k += len(v)
    V = np.vstack(V); T = np.vstack(T); u, inv = np.unique(np.round(V, 5), axis=0, return_inverse=True); T = inv.reshape(-1)[T]; T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])]; _, q = np.unique(np.sort(T, 1), axis=0, return_index=True); T = T[q]
    put('Skin', 'skin', *outer(u, T))
    S = Names(S0, key); mk = lambda n, v, t, lay='fascia': S0.__setitem__(n, dict(layer=lay, v=A(v, float), t=A(t, int), parent=None, own=1))

    def grid(P, closed):      # rows of points to triangles
        n, m, _ = P.shape; F = []
        for i in range(n - 1):
            for j in range(m if closed else m - 1): a, b, c, d = i * m + j, i * m + (j + 1) % m, (i + 1) * m + j, (i + 1) * m + (j + 1) % m; F += [[a, b, c], [b, d, c]]
        return P.reshape(-1, 3), F
    def wrap(name, parts, path, off, K=40, arc=None, soft=2, grow=None):
        # path: points of the middle line. At each point the parts are cut, and a ring is put round the cut.
        path = A(path, float); D = np.gradient(path, axis=0); D /= np.linalg.norm(D, axis=1)[:, None]; th = np.linspace(0, 2 * np.pi, K, endpoint=False); rad = []; cen = []; fr = []
        for o, d in zip(path, D):
            if d[2] > 0: d = -d
            u = np.cross(d, [0, 1, 0]); u /= np.linalg.norm(u); u = u * np.sign(u[0] or 1); w = np.cross(d, u); w = w * np.sign(w[1] or 1)
            q = [section(S[p], o, d) for p in parts]; q = [x[np.linalg.norm(x - o, axis=1) < .11] for x in q]; q = np.vstack(q) if q else np.zeros((0, 3))
            if len(q) < 4: rad.append(None); cen.append(None); fr.append((u, w)); continue
            e = np.stack([(q - o) @ u, (q - o) @ w], 1); h = e[ConvexHull(e).vertices]; c = (h.min(0) + h.max(0)) / 2; h = h - c; r = np.zeros(K)
            for j, a in enumerate(th):
                g = A([np.cos(a), np.sin(a)]); best = 0
                for x, y in zip(h, np.roll(h, -1, 0)):
                    ed = y - x; det = g[0] * -ed[1] + g[1] * ed[0]
                    if abs(det) < 1e-12: continue
                    s = (x[0] * -ed[1] + x[1] * ed[0]) / det; l = (g[0] * x[1] - g[1] * x[0]) / det
                    if s > 0 and -1e-6 <= l <= 1 + 1e-6: best = max(best, s)
                r[j] = best
            rad.append(r); cen.append(c); fr.append((u, w))
        ok = [i for i, r in enumerate(rad) if r is not None]
        if len(ok) < 2: raise ValueError(name)
        a, b = ok[0], ok[-1] + 1; rad = [rad[i] if rad[i] is not None else rad[max(j for j in ok if j < i)] for i in range(a, b)]; cen = [cen[i] if cen[i] is not None else cen[max(j for j in ok if j < i)] for i in range(a, b)]
        rad = nd.gaussian_filter1d(nd.gaussian_filter1d(A(rad), soft, axis=0, mode='nearest'), 1.2, axis=1, mode='wrap') + off; cen = nd.gaussian_filter1d(A(cen), soft, axis=0, mode='nearest')
        if grow is not None: rad = rad + np.interp(np.arange(len(rad)), [0, len(rad) - 1], grow)[:, None]
        if arc: j = [k for k in range(-K, 2 * K) if arc[0] <= k * 360 / K <= arc[1]]
        else: j = list(range(K))
        P = np.stack([[path[a + i] + fr[a + i][0] * (cen[i][0] + rad[i][k % K] * np.cos(th[k % K])) + fr[a + i][1] * (cen[i][1] + rad[i][k % K] * np.sin(th[k % K])) for k in j] for i in range(b - a)])
        mk(name, *grid(P, not arc)); return P
    # angles: 0 = to the left of the body, 90 = back, 180 = right, 270 = front
    def coat(name, parts, off, h=.0016, close=.006, keep=None, cap=None):     # a bag round some parts, with the gaps closed
        v = np.vstack([S[p]['v'] for p in parts]); k = 0; T = []
        for p in parts: T.append(S[p]['t'] + k); k += len(S[p]['v'])
        t = np.vstack(T); m = close + off + 5 * h; lo = v.min(0) - m; sh = np.ceil((v.max(0) + m - lo) / h).astype(int); g = np.zeros(sh, bool); a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]; L = np.maximum(np.linalg.norm(b - a, axis=1), np.linalg.norm(c - a, axis=1)); mm = min(24, int(np.ceil(np.percentile(L, 99.5) / h * 1.4)) + 1)
        for i in range(mm + 1):
            for j in range(mm + 1 - i): q = np.floor((a + (b - a) * i / mm + (c - a) * j / mm - lo) / h).astype(int); g[tuple(q.T)] = True
        d = nd.distance_transform_edt(~g) * h; far = d > close; lab, _ = nd.label(far); out = lab == lab[0, 0, 0]; f = nd.gaussian_filter((nd.distance_transform_edt(~out) * h - (close - off)).astype('f4'), 1.6); V, F, _, _ = marching_cubes(f, 0); V = V * h + lo + h / 2; F = F[:, ::-1]
        if keep is not None: F = F[keep(V[F].mean(1))]; u = np.unique(F); num = np.zeros(len(V), int); num[u] = np.arange(len(u)); V = V[u]; F = num[F]
        mk(name, V, F)
    def drape(name, parts, ax, sign, us, vs, off, mask=None, fill=.02, soft=1.5):
        # A cloth that lies on some parts. ax: the direction, sign: the side it lies on. us, vs: the grid on the other two directions.
        o = [k for k in range(3) if k != ax]; v = np.vstack([S[p]['v'] for p in parts]); extra = []
        for p in parts: q = S[p]; a = q['v'][q['t']]; extra += [a.mean(1), (a[:, 0] + a[:, 1]) / 2, (a[:, 1] + a[:, 2]) / 2]
        v = np.vstack([v] + extra); Z = np.full((len(us), len(vs)), np.nan); du = (us[1] - us[0]) * 1.2; dv = (vs[1] - vs[0]) * 1.2
        for i, x in enumerate(us):
            m = v[np.abs(v[:, o[0]] - x) < du]
            for j, y in enumerate(vs):
                q = m[np.abs(m[:, o[1]] - y) < dv, ax]
                if len(q): Z[i, j] = q.max() if sign > 0 else q.min()
        no = np.isnan(Z)
        if no.any(): dist, ix = nd.distance_transform_edt(no, return_indices=True); Z = Z[tuple(ix)]
        Z = nd.gaussian_filter(Z, soft, mode='nearest') + sign * off; P = np.zeros((len(us), len(vs), 3)); P[..., o[0]] = A(us)[:, None]; P[..., o[1]] = A(vs)[None]; P[..., ax] = Z; V, F = grid(P, False)
        if mask is not None: F = A(F); F = F[A([mask(V[f].mean(0)) for f in F])]; u = np.unique(F); num = np.zeros(len(V), int); num[u] = np.arange(len(u)); V = V[u]; F = num[F]
        mk(name, V, F)
    zz = lambda a, b, n: np.linspace(a, b, n); cv = lambda n: S[{'C1': 'Atlas C1', 'C2': 'Axis C2'}.get(n, 'Vertebra ' + n)]['v'].mean(0)[2]; both = lambda *n: [x + '.' + s for x in n for s in 'lr']
    up = lambda x, y, a, b, n: [[x, y, z] for z in zz(a, b, n)]
    # ---------- neck
    vert = ['Atlas C1', 'Axis C2'] + ['Vertebra ' + v for v in ('C3', 'C4', 'C5', 'C6', 'C7', 'T1', 'T2', 'T3')]
    deep = vert + both('Longus colli', 'Longus capitis', 'Scalenus anterior', 'Scalenus medius', 'Levator scapulae', 'Splenius cervicis', 'Splenius capitis', 'Semispinalis')
    deep = [p for p in deep if S.find(p) in S0]; wrap('Prevertebral fascia', deep, up(0, .02, 1.548, cv('T1') + .004, 26), .0016)
    fr_ = vert + [p for p in both('Longus colli', 'Longus capitis') if S.find(p) in S0]
    wrap('Alar fascia', fr_, up(0, .02, 1.545, cv('T2'), 26), .0042, arc=(215, 325))
    ph = [p for p in ['Oropharynx', 'Laryngopharynx', 'Nasopharynx', 'Oesophagus', 'Trachea', 'Thyroid cartilage', 'Cricoid cartilage', 'Thyroid gland'] + both('Superior pharyngeal constrictor', 'Middle pharyngeal constrictor', 'Inferior pharyngeal constrictor') if S.find(p) in S0]; print('neck column', ph)
    low = [p for p in ph if not re.search('Naso|Oro|Superior|Middle', p)]
    wrap('Pretracheal fascia', low, up(0, 0, 1.487, 1.372, 22), .0016, arc=(170, 370)); wrap('Buccopharyngeal fascia', ph, up(0, 0, 1.552, 1.385, 28), .0012, arc=(12, 168))
    for s, sg in (('l', 1), ('r', -1)):
        cca = 'Left common carotid artery' if s == 'l' else 'Right common carotid artery'; path = [[sg * .028, -.002, z] for z in zz(1.55, 1.418, 24)]
        wrap('Wall of carotid sheath.' + s, [cca, 'Internal carotid artery.' + s, 'Internal jugular vein.' + s, 'Vagus nerve X.' + s], path, .0014, K=24)
        lu = [p for p in (('Superior lobe of left lung',) if s == 'l' else ('Superior lobe of right lung',))]; top = S[lu[0]]['v'][:, 2].max(); coat('Suprapleural membrane.' + s, lu, .0032, h=.0014, close=.006, keep=lambda c: c[:, 2] > top - .024)
        ax = S['Axillary artery.' + s]['v']; o = np.argsort(ax[:, 0] * sg); L = [ax[q].mean(0) for q in np.array_split(o, 12)]; cords = [p for p in ('Axillary artery.' + s, 'Axillary vein.' + s, 'Lateral cord of brachial plexus.' + s, 'Medial cord of brachial plexus.' + s, 'Posterior cord of brachial plexus.' + s) if S.find(p) in S0]; tubewrap(S, mk, grid, 'Axillary sheath.' + s, cords, L, .0022)
        # abdomen
        ra = 'Rectus abdominis.' + s; v = S[ra]['v']; hi, lo = v[:, 2].max(), v[:, 2].min(); arcu = lo + (hi - lo) * .27; path = [[sg * .035, 0, z] for z in zz(hi - .012, lo + .012, 30)]
        wrap('Anterior rectus sheath.' + s, [ra], path, .0016, arc=(180, 360)); wrap('Posterior rectus sheath.' + s, [ra], [q for q in path if q[2] > arcu], .0016, arc=(0, 180))
        coat('Renal fascia.' + s, ['Kidney.' + s, 'Suprarenal gland.' + s], .0075, h=.0022, close=.012)
        # groin, pelvis
        fv = ['Femoral artery.' + s, 'Femoral vein.' + s]; t0 = min(S[n]['v'][:, 2].max() for n in fv) - .002; mid = lambda z: np.mean([section(S[n], A([0, 0, z]), A([0, 0, 1.])).mean(0) for n in fv], 0); tubewrap(S, mk, grid, 'Femoral sheath.' + s, fv, [mid(z) for z in zz(t0, t0 - .042, 12)], .0022, med=(-sg, .010))
        ob = S['Obturator internus.' + s]['v']; drape('Obturator fascia.' + s, ['Obturator internus.' + s], 0, -sg, zz(np.percentile(ob[:, 1], 8), np.percentile(ob[:, 1], 80), 26), zz(np.percentile(ob[:, 2], 4), np.percentile(ob[:, 2], 96), 26), .0012, mask=lambda c, ob=ob: np.linalg.norm(ob[:, 1:] - c[1:], axis=1).min() < .006 and abs(c[0]) > .02)
        coat('Sheath of eyeball.' + s, ['Sclera.' + s], .0011, h=.0009, close=.003, keep=lambda c, m=S['Sclera.' + s]['v'].mean(0): c[:, 1] > m[1] - .005)
    # ---------- pericardium, pelvis, perineum
    heart = ['Left ventricle', 'Right ventricle', 'Left atrium', 'Right atrium']; coat('Pericardium', heart, .0035, h=.002, close=.016)
    lev = [p for p in both('Pubococcygeus', 'Iliococcygeus', 'Puborectalis', 'Coccygeus') if S.find(p) in S0]; lv = np.vstack([S[p]['v'] for p in lev]); drape('Fascia over pelvic diaphragm', lev, 2, 1, zz(-.058, .058, 46), zz(lv[:, 1].min(), lv[:, 1].max(), 40), .0012, mask=lambda c: np.linalg.norm(lv[:, :2] - c[:2], axis=1).min() < .005 and (abs(c[0]) > .011 or c[1] > .05))
    hb = S['Hip bone.l']['v']; ram = lambda y: hb[(np.abs(hb[:, 1] - y) < .004) & (hb[:, 2] < .835), 0].min()
    def tri(n, z0, y0, y1, k, hole=None):
        ys = zz(y0, y1, 16); P = np.stack([[[x, y, z0(y)] for x in zz(-1, 1, 21) * (ram(y) + .001)] for y in ys]); V, F = grid(P, False); mk(n, V, F)
    tri('Perineal membrane', lambda y: .8085 + (y - .0) * -.02, -.022, .030, 0)
    per = ['Bulbospongiosus', 'Ischiocavernosus', 'Corpus spongiosum of penis', 'Corpora cavernosa'] + both('Superf. transverse perineal'); pv = np.vstack([S[p]['v'] for p in per if S.find(p) in S0]); drape('Colles fascia', [p for p in per if S.find(p) in S0], 2, -1, zz(-.044, .044, 34), zz(-.020, .040, 24), .0030, mask=lambda c: abs(c[0]) < ram(np.clip(c[1], -.02, .03)) + .004, soft=2)
    coat('Buck fascia', ['Corpora cavernosa', 'Corpus spongiosum of penis', 'Glans penis'] if S.find('Glans penis') in S0 else ['Corpora cavernosa', 'Corpus spongiosum of penis'], .0014, h=.0011, close=.004, keep=lambda c: c[:, 1] < -.022)
    rc = S['Rectum and anal canal']['v']; pr = S['Prostate']['v']; drape('Rectoprostatic fascia', ['Rectum and anal canal'], 1, -1, zz(-.017, .017, 16), zz(pr[:, 2].min(), pr[:, 2].max() + .022, 18), .0014)
    sa = S['Sacrum']['v']; drape('Presacral fascia', ['Sacrum'], 1, -1, zz(-.032, .032, 24), zz(sa[:, 2].min() + .012, sa[:, 2].max() - .022, 26), .0026, soft=2.5); coat('Mesorectal fascia', ['Rectum and anal canal'], .0085, h=.002, close=.012, keep=lambda c: (c[:, 2] > pr[:, 2].min()))
    # ---------- the fat layer below the skin: the skin, moved in. On the abdomen it has two layers.
    sk = S0['Skin']; v, t = sk['v'], sk['t']; f = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]); n = np.zeros_like(v); [np.add.at(n, t[:, i], f) for i in range(3)]; n /= np.linalg.norm(n, axis=1)[:, None] + 1e-15
    into = 1 if np.ptp((v + n * .003)[:, 0]) < np.ptp(v[:, 0]) else -1;  box = lambda c, x, y0, y1, z0, z1: (np.abs(c[:, 0]) < x) & (c[:, 1] > y0) & (c[:, 1] < y1) & (c[:, 2] > z0) & (c[:, 2] < z1)
    def under(name, off, keep, bx=None):
        c = v[t].mean(1); q = t[keep(c)]; u = np.unique(q); num = np.zeros(len(v), int); num[u] = np.arange(len(u)); w = nd_smooth(n, t); r = (v + w * off * into)[u]; r = r if bx is None else np.clip(r, [-bx[0], -9, bx[1]], [bx[0], 9, bx[2]]); mk(name, r, num[q], 'skin' if name != 'Scarpa fascia' else 'fascia')
    um = S['Umbilicus']['v'].mean(0)[2] if 'Umbilicus' in S0 else 1.02
    under('Camper fascia', .0035, lambda c: box(c, .14, -.2, -.02, .855, um + .055), (.136, .866, um + .044)); under('Scarpa fascia', .0075, lambda c: box(c, .14, -.2, -.02, .855, um + .055), (.136, .866, um + .044)); under('Superficial fascia', .0030, lambda c: (c[:, 2] < 1.62) & ~box(c, .14, -.2, -.02, .86, um + .05))

def nd_smooth(n, t):
    from scipy.sparse import coo_matrix
    N = len(n); i = np.r_[t[:, 0], t[:, 1], t[:, 2]]; j = np.r_[t[:, 1], t[:, 2], t[:, 0]]; M = coo_matrix((np.ones(len(i)), (i, j)), (N, N)).tocsr()
    for _ in range(4): n = n + .5 * (M @ n); n /= np.linalg.norm(n, axis=1)[:, None] + 1e-15
    return n

def tubewrap(S, mk, grid, name, parts, path, off, K=20, med=None):      # a round sheath along a curved line
    from scipy.ndimage import gaussian_filter1d as g1
    P = g1(np.array(path, float), 1, axis=0, mode='nearest'); D = np.gradient(P, axis=0); D /= np.linalg.norm(D, axis=1)[:, None]; th = np.linspace(0, 2 * np.pi, K, endpoint=False); R = []; F = []
    u = np.cross(D[0], [0, 1, 0]); u /= np.linalg.norm(u)
    for i, (o, d) in enumerate(zip(P, D)):
        u = u - d * (u @ d); u /= np.linalg.norm(u); w = np.cross(d, u); q = [section(S[p], o, d) for p in parts]; q = [x[np.linalg.norm(x - o, axis=1) < .028] for x in q]; q = np.vstack(q); F.append((o, u, w))
        if med is not None and len(q): q = np.vstack([q, q[(q[:, 0] * med[0]).argmax()] + [med[0] * med[1] * (1 - i / len(P)), 0, 0]])
        R.append([max(.003, ((q - o) @ (np.cos(a) * u + np.sin(a) * w)).max()) if len(q) else np.nan for a in th])
    R = np.array(R); ok = ~np.isnan(R[:, 0]); R = np.stack([np.interp(np.arange(len(R)), np.where(ok)[0], R[ok, k]) for k in range(K)], 1); R = g1(g1(R, 1, axis=0, mode='nearest'), 1, axis=1, mode='wrap') + off
    Q = np.stack([[o + (np.cos(a) * u + np.sin(a) * w) * r for a, r in zip(th, row)] for (o, u, w), row in zip(F, R)]); mk(name, *grid(Q, True))

def split(put, n, v, t):       # one mesh for two lungs: left and right
    c = v[t].mean(1)[:, 0]
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    N = len(v); i = np.r_[t[:, 0], t[:, 1]]; j = np.r_[t[:, 1], t[:, 2]]; k, lab = connected_components(coo_matrix((np.ones(len(i)), (i, j)), (N, N)), directed=False); L = lab[t[:, 0]]; mid = np.array([np.average(v[lab == x][:, 0]) if (lab == x).any() else 0 for x in range(k)]) if k < 400 else None
    s = (mid[L] > 0) if mid is not None else c > 0; print('pleura pieces', k, v.min(0), v.max(0))
    for q, a in ((s, 'l'), (~s, 'r')):
        T = t[q]; u = np.unique(T)
        if not len(u): continue
        num = np.zeros(N, int); num[u] = np.arange(len(u)); put(n + '.' + a, 'fascia', v[u], num[T])
