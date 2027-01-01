# Parts that the open model does not have. We draw them from the usual position in the body: a guide, not a scan.
# The website marks them as "our drawing" (own = 1).
import re
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

def skins():      # the male and the female skin: points, points, triangles. Made from MakeHuman (CC0) and fitted to this skeleton.
    import os; z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'skin.npz')); g = lambda k: z['low'] + z[k].astype(float) * float(z['step']); return g('male'), g('female'), z['faces'].astype(int)

class Names:      # finds a part by its clean name, for example 'Vagus nerve X.l' for 'Vagus nerve (X).l'
    def __init__(me, S, key): me.S = S; me.at = {key(n): n for n in S}; me.at.update({k[:-2]: n for k, n in list(me.at.items()) if re.match('(Left|Right) ', k) and k[-2:] in ('.l', '.r')})
    def find(me, n): return n if n in me.S else me.at.get(n, n)
    def __getitem__(me, n): return me.S[me.find(n)]
    def __setitem__(me, n, v): me.S[n] = v

def draw(S, tube, line, z, fibres, key):
    S = Names(S, key); line_ = line; line = lambda n, *a: line_(S.find(n), *a)
    A = np.array; pt = lambda n, zz: (lambda L: L[np.abs(L[:, 2] - zz).argmin()])(line(n))
    def T(name, layer, P, r, parent=None, k=7):
        tube(name, [A(p, float) for p in P], r, S.find(parent) if parent else None, k); p = S[name]; p['layer'] = layer
        if parent and layer != 'organ':       # the flow goes on from the nearest point of the parent
            q = S[parent]; p['f'] = p['f'] + (q['f'][cKDTree(q['v']).query(A(P[0], float))[1]] if 'f' in q and np.isfinite(q['f']).all() else 0)
        if layer == 'organ': p.pop('f', None)
    def blob(name, layer, caps, h=.0008, join=.003, squash=None, parent=None):
        # caps: [point a, point b, radius a, radius b]. They melt together. squash: the size in x, y, z.
        q = A(squash or (1, 1, 1), float); C = [(A(a, float) / q, A(b, float) / q, ra, rb) for a, b, ra, rb in caps]; m = max(max(c[2:]) for c in C) + .004
        lo = np.min([np.minimum(a, b) for a, b, *_ in C], 0) - m; hi = np.max([np.maximum(a, b) for a, b, *_ in C], 0) + m; sh = np.ceil((hi - lo) / h).astype(int); X = np.stack(np.meshgrid(*[np.arange(s) for s in sh], indexing='ij'), -1) * h + lo; f = None
        for a, b, ra, rb in C:
            d = b - a; t = np.clip(((X - a) @ d) / max(d @ d, 1e-12), 0, 1); e = np.linalg.norm(X - a - t[..., None] * d, axis=-1) - (ra + (rb - ra) * t)
            if f is None: f = e
            else: u = np.clip(.5 + .5 * (e - f) / join, 0, 1); f = e * (1 - u) + f * u - join * u * (1 - u)
        V, F, _, _ = marching_cubes(f, 0); S[name] = dict(layer=layer, v=(V * h + lo) * q, t=F, parent=parent, own=1); return S[name]
    def curve(P, n):       # a smooth line with n points at equal steps
        from scipy.interpolate import CubicSpline
        P = A(P, float); k = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; c = CubicSpline(k, P); q = c(np.linspace(0, k[-1], 400)); k = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; return np.stack([np.interp(np.linspace(0, k[-1], n), k, q[:, i]) for i in range(3)], 1)
    def rings(name, R):    # closes a list of rings (n, k, 3) to one surface
        n, k, _ = R.shape; V = np.vstack([R.reshape(-1, 3), R[0].mean(0), R[-1].mean(0)]); F = [f for i in range(n - 1) for j in range(k) for a, b, c, d in [(i * k + j, i * k + (j + 1) % k, (i + 1) * k + j, (i + 1) * k + (j + 1) % k)] for f in ([a, b, c], [b, d, c])]
        for j in range(k): F += [[n * k, (j + 1) % k, j], [n * k + 1, (n - 1) * k + j, (n - 1) * k + (j + 1) % k]]
        S[name] = dict(layer='organ', v=V, t=A(F), parent=None, own=1)
    def womb():            # a pear, flat from front to back: cervix, isthmus, body, fundus. It bends forward over the bladder.
        n, k = 64, 48; c = curve([[0, .0235, .8500], [0, .0190, .8620], [0, .0090, .8745], [0, -.0040, .8835], [0, -.0165, .8880], [0, -.0270, .8895]], n); u = np.linspace(0, 1, n); d = np.gradient(c, axis=0); d /= np.linalg.norm(d, axis=1)[:, None]; x = A([1., 0, 0]); y = np.cross(d, x)
        from scipy.interpolate import PchipInterpolator as I
        w = I([0, .06, .22, .36, .60, .80, .90, .97, 1], [.0050, .0105, .0118, .0104, .0150, .0215, .0222, .0150, .0010])(u); h = I([0, .06, .22, .36, .60, .80, .90, .97, 1], [.0045, .0098, .0110, .0094, .0118, .0128, .0112, .0068, .0008])(u); a = np.linspace(0, 2 * np.pi, k, endpoint=False)
        R = c[:, None] + (w[:, None] * np.cos(a))[..., None] * x + (h[:, None] * np.sin(a))[..., None] * y[:, None]; rings('Uterus', R)
    def trumpet(name, P):  # the uterine tube: narrow isthmus, wide ampulla, then an open funnel with fingers (fimbriae)
        n, k = 70, 54; c = curve(P, n); u = np.linspace(0, 1, n); r = np.interp(u, [0, .30, .42, .62, .82, .90, .96, 1], [.0014, .0015, .0021, .0032, .0030, .0032, .0042, .0052]); d = np.gradient(c, axis=0); d /= np.linalg.norm(d, axis=1)[:, None]; e = np.cross(d[0], [0, 0, 1]); R = []; a = np.linspace(0, 2 * np.pi, k, endpoint=False); f = np.cos(9 * a)
        for i in range(n):
            e = e - d[i] * (e @ d[i]); e /= np.linalg.norm(e); g = np.cross(d[i], e); circle = np.cos(a)[:, None] * e + np.sin(a)[:, None] * g; m = np.clip((u[i] - .9) / .1, 0, 1); wave = .00025 * np.sin(u[i] * 60) * np.clip((u[i] - .35) * 5, 0, 1) * (1 - m); R.append(c[i] + circle * (r[i] + wave + .0009 * m * f)[:, None])
        for q, z1, am in ((.0066, .0016, 1.), (.0072, .0030, 1.), (.0062, .0028, 1.), (.0048, .0012, .5), (.0030, -.0012, .2), (.0010, -.0030, 0)): R.append(c[-1] + circle * (q + .0019 * am * f)[:, None] + d[-1] * (z1 + .0014 * am * f)[:, None])
        rings(name, A(R))
    def muscle(name): p = S[name]; p['m'], p['w'] = fibres(name, p['v'], p['t'], np.zeros(len(p['t']), bool))
    def shell(name, src, keep, off):       # a thin muscle that lies on another part
        q = S[src]; v, t = q['v'], q['t']; f = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]); n = np.zeros_like(v); [np.add.at(n, t[:, i], f) for i in range(3)]; n /= np.linalg.norm(n, axis=1)[:, None] + 1e-15
        if np.einsum('ij,ij->i', v[t[:, 0]] - v.mean(0), np.cross(v[t[:, 1]] - v.mean(0), v[t[:, 2]] - v.mean(0))).sum() < 0: n = -n
        t = t[(v[t][:, :, 1] > keep).any(1)]; v = v.copy(); v[:, 1] = np.maximum(v[:, 1], keep); u = np.unique(t); num = np.zeros(len(v), int); num[u] = np.arange(len(u)); S[name] = dict(layer='muscle', v=(v + n * off)[u], t=num[t], parent=None, own=1); muscle(name)
    def edge(names, y, zz, sg, r=.012):    # the most lateral point of some parts near a height
        v = np.vstack([S[n]['v'] for n in names]); m = v[(np.abs(v[:, 2] - zz) < r) & (np.abs(v[:, 1] - y) < r)]; m = m if len(m) else v[np.linalg.norm(v[:, 1:] - [y, zz], axis=1).argsort()[:5]]; return A([m[(m[:, 0] * sg).argmax(), 0] + sg * .0015, y, zz])
    dome = lambda x, y: (lambda v: v[np.linalg.norm(v[:, :2] - [x, y], axis=1) < .012, 2].max())(S['Diaphragm']['v'])
    back = {s: line('Sympathetic trunk.' + s) for s in 'lr'}; near = lambda L, zz: L[np.abs(L[:, 2] - zz).argmin()]
    H = ['Right atrium', 'Superior vena cava']; HL = ['Left ventricle', 'Left atrium']
    # The model has a box for the optic chiasm. We draw the X: two nerves in, two tracts out.
    blob('Optic chiasm', 'organ', [[[g * .0058, y, z], [0, -.0172, 1.6105], .0021, .0026] for g in (1, -1) for y, z in ((-.0238, 1.6066), (-.0115, 1.6128))], h=.0003, join=.0016, squash=(1, 1, .75))
    for s, sg in (('l', 1), ('r', -1)):
        sc = S['Scalenus anterior.' + s]['v']; fr = lambda zz: (lambda m: m[m[:, 1].argmin()] + [0, -.0015, 0])(sc[np.abs(sc[:, 2] - zz) < .006])
        c4 = [sg * .021, .012, z('C4')]
        if s == 'r': low = [edge(H, -.018, 1.368, sg), edge(H, -.022, 1.345, sg), edge(H, -.030, 1.31, sg), edge(H, -.032, 1.28, sg)]; end = [low[-1][0] - .002, -.034]
        else: low = [[.030, -.022, 1.398], edge(['Aortic arch'], -.012, 1.375, sg), edge(HL + ['Pulmonary trunk'], -.030, 1.335, sg), edge(HL, -.035, 1.30, sg), edge(HL, -.040, 1.27, sg)]; end = [low[-1][0], -.042]
        T('Phrenic nerve.' + s, 'nerve', [c4, fr(1.475), fr(1.45), fr(1.425), [sg * .026, -.012, 1.408]] + low + [[*end, dome(*end) + .001]], .0011)
        vg = 'Vagus nerve X.' + s
        if s == 'l': T('Recurrent laryngeal nerve.l', 'nerve', [pt(vg, 1.372), [.021, -.004, 1.354], [.014, .006, 1.353], [.0135, .012, 1.375], [.0125, .012, 1.41], [.0125, .010, 1.44], [.012, .004, 1.462]], .0009, vg)
        else: T('Recurrent laryngeal nerve.r', 'nerve', [pt(vg, 1.418), [-.022, -.006, 1.404], [-.019, .004, 1.404], [-.0145, .010, 1.418], [-.0135, .010, 1.44], [-.012, .004, 1.462]], .0009, vg)
        T('Superior laryngeal nerve.' + s, 'nerve', [pt(vg, 1.54), [sg * .023, .004, 1.52], [sg * .021, -.004, 1.500], [sg * .020, -.013, 1.486], [sg * .014, -.021, 1.468]], .0008, vg)
        B = back[s]; co = S['Coeliac trunk']['v'].mean(0); T('Greater splanchnic nerve.' + s, 'nerve', [near(B, z('T6')), near(B, z('T8')) + [-sg * .004, -.007, 0], near(B, z('T10')) + [-sg * .007, -.012, 0], near(B, z('T12')) + [-sg * .006, -.016, 0], [co[0] + sg * .008, co[1] + .004, co[2] - .002]], .0010, 'Sympathetic trunk.' + s)
        hy = 'Hypoglossal nerve XII.' + s; T('Ansa cervicalis.' + s, 'nerve', [pt(hy, 1.525), [sg * .031, -.006, 1.505], [sg * .032, -.014, 1.475], [sg * .033, -.017, 1.452], [sg * .037, -.010, 1.462], [sg * .037, .000, 1.49], [sg * .026, .010, z('C3')]], .0008, hy)
        oc = np.vstack([S[n]['v'] for n in ('Occipital bone', 'Parietal bone.' + s)]); hd = lambda x, zz: (lambda m: [x, m[:, 1].max() + .003, zz])(oc[(np.abs(oc[:, 2] - zz) < .006) & (np.abs(oc[:, 0] - x) < .008)])
        T('Greater occipital nerve.' + s, 'nerve', [[sg * .013, .024, z('C2')], [sg * .020, .042, z('C2') - .001], [sg * .021, .062, z('C2') + .018]] + [hd(sg * x, zz) for x, zz in ((.024, 1.578), (.028, 1.60), (.032, 1.625), (.036, 1.65))], .0009)
        T('Inferior gluteal nerve.' + s, 'nerve', [[sg * .028, .050, .905], [sg * .045, .056, .885], [sg * .058, .064, .870], [sg * .070, .078, .868], [sg * .084, .080, .862]], .0012)
        ec = 'External carotid artery.' + s
        T('Superior thyroid artery.' + s, 'artery', [pt(ec, 1.489), [sg * .028, -.012, 1.490], [sg * .021, -.018, 1.484], [sg * .017, -.026, 1.474], [sg * .013, -.034, 1.464]], .0011, ec)
        T('Lingual artery.' + s, 'artery', [pt(ec, 1.503), [sg * .028, -.010, 1.510], [sg * .022, -.021, 1.507], [sg * .015, -.036, 1.511], [sg * .009, -.054, 1.516], [sg * .006, -.070, 1.527]], .0012, ec)
        T('Posterior auricular artery.' + s, 'artery', [pt(ec, 1.548)] + [edge(['Temporal bone.' + s, 'Parietal bone.' + s], y, zz, sg) + [sg * .002, 0, 0] for y, zz in ((.012, 1.562), (.024, 1.575), (.030, 1.60), (.034, 1.62))], .0009, ec)
        an = 'Anterior division of internal iliac artery.' + s; a0 = S[an]['v']; a0 = a0[a0[:, 2].argmin()]
        T('Middle rectal artery.' + s, 'artery', [a0, [sg * .036, .032, .895], [sg * .034, .042, .868], [sg * .024, .046, .852]], .0009, an)
        T('Superior vesical artery.' + s, 'artery', [a0, [sg * .042, .002, .900], [sg * .040, -.008, .880], [sg * .030, -.012, .872]], .0010, an)
        T('Inferior vesical artery.' + s, 'artery', [a0, [sg * .040, .022, .890], [sg * .034, .030, .858], [sg * .024, .024, .836], [sg * .018, .016, .826]], .0009, an)
        ip = 'Internal pudendal artery.' + s; T('Inferior rectal artery.' + s, 'artery', [pt(ip, .826), [sg * .032, .048, .818], [sg * .020, .052, .812], [sg * .011, .052, .808]], .0008, ip)
        # female vessels
        T('Uterine artery.' + s, 'artery', [a0, [sg * .040, .020, .895], [sg * .034, .025, .862], [sg * .022, .025, .858], [sg * .0155, .020, .866], [sg * .021, .010, .878], [sg * .026, .000, .888], [sg * .036, .002, .895]], .0011, an)
        T('Vaginal artery.' + s, 'artery', [a0, [sg * .041, .024, .885], [sg * .030, .028, .852], [sg * .014, .022, .836], [sg * .013, .016, .820]], .0009, an)
        tv = line(('Left' if s == 'l' else 'Right') + ' testicular artery'); tv = tv[tv[:, 2] > .955]; ov = [sg * .046, .020, .897]; go = [p for p in tv[::2]] + [[sg * .056, .004, .935], [sg * .053, .012, .912], ov]
        T('Ovarian artery.' + s, 'artery', go, .0010, 'Abdominal aorta')
        T('Ovarian vein.' + s, 'vein', ([p + [sg * .0035, 0, 0] for p in line(('Left' if s == 'l' else 'Right') + ' testicular vein') if p[2] > .955] or go) + [[sg * .059, .004, .935], [sg * .056, .012, .912], A(ov) + [sg * .002, .001, 0]], .0013, 'Left renal vein' if s == 'l' else 'Inferior vena cava abdominal part')
        # female organs of each side
        blob('Ovary.' + s, 'organ', [[[sg * .041, .015, .894], [sg * .043, .028, .899], .0055, .0055]], h=.0007)
        trumpet('Uterine tube.' + s, [[sg * .0185, -.0135, .8885], [sg * .027, -.0115, .8945], [sg * .038, -.006, .9020], [sg * .0475, .004, .9070], [sg * .0530, .0155, .9070], [sg * .0530, .0250, .9040], [sg * .0505, .0305, .9015]])
        blob('Vestibular bulb.' + s, 'organ', [[[sg * .005, -.016, .797], [sg * .011, -.002, .797], .0022, .0040], [[sg * .011, -.002, .797], [sg * .011, .008, .798], .0040, .0035]], h=.0006)
        blob('Greater vestibular gland.' + s, 'organ', [[[sg * .012, .014, .799], [sg * .0122, .016, .799], .0032, .0032]], h=.0006)
        blob('Superf. transverse perineal.' + s, 'muscle', [[[sg * .040, .044, .8035], [sg * .022, .036, .8035], .0030, .0026], [[sg * .022, .036, .8035], [sg * .003, .031, .8040], .0026, .0028]], squash=(1, 1.5, .8), h=.0007); muscle('Superf. transverse perineal.' + s)
        blob('Deep transverse perineal.' + s, 'muscle', [[[sg * .034, .030, .8115], [sg * .004, .026, .8105], .0030, .0030], [[sg * .030, .020, .8115], [sg * .004, .019, .8105], .0030, .0030]], squash=(1, 2.2, .6), join=.004, h=.0006); muscle('Deep transverse perineal.' + s)
        ear(S, blob, T, s, sg)
    womb()
    blob('Vagina', 'organ', [[[0, .023, .853], [0, .018, .834], .0062, .0056], [[0, .018, .834], [0, .006, .798], .0056, .0052]], squash=(2.0, 1, 1), join=.006)
    b = S['Urinary bladder']; v = b['v'].copy(); v[:, 1] = -.040 + (v[:, 1] + .040) * .62; v[:, 2] = .822 + (v[:, 2] - .829) * .92; S['Female bladder'] = dict(layer='organ', v=v, t=b['t'].copy(), parent=None, own=1)
    T('Female urethra', 'organ', [[0, -.008, .824], [0, -.011, .812], [0, -.015, .7965]], .0024, k=10)
    blob('Clitoris', 'organ', [[[.027, .020, .8045], [.012, -.010, .803], .0028, .0030], [[-.027, .020, .8045], [-.012, -.010, .803], .0028, .0030], [[.012, -.010, .803], [.0015, -.027, .806], .0030, .0032], [[-.012, -.010, .803], [-.0015, -.027, .806], .0030, .0032], [[0, -.027, .806], [0, -.035, .799], .0036, .0034]], h=.0006)
    blob('Perineal body', 'organ', [[[0, .030, .805], [0, .0285, .8105], .0040, .0036]], h=.0007)
    blob('External urethral sphincter', 'muscle', [[[0, .0128, .8060], [0, .0150, .8085], .0062, .0062]], h=.0006); muscle('External urethral sphincter')
    shell('Bulbospongiosus', 'Corpus spongiosum of penis', -.022, .0014)
    shell('Ischiocavernosus', 'Corpora cavernosa', -.004, .0014)
    # the female muscles of the perineum, the vulva and the breast
    shell('Female bulbospongiosus.l', 'Vestibular bulb.l', -1, .0014); shell('Female bulbospongiosus.r', 'Vestibular bulb.r', -1, .0014); shell('Female ischiocavernosus', 'Clitoris', -.006, .0014)
    ring = [[.0050 * np.cos(a), -.0125 + .0050 * np.sin(a), .808] for a in np.linspace(0, 2 * np.pi, 13)]; blob('Female urethral sphincter', 'muscle', [[a, b, .0021, .0021] for a, b in zip(ring, ring[1:])], squash=(1, 1, 1.4), h=.0005); q = S['Female urethral sphincter']; q['v'][:, 2] += .808 - q['v'][:, 2].mean(); muscle('Female urethral sphincter')
    _, fs, ft = skins(); fp = cKDTree(fs[:, [0, 2]]); chest = np.vstack([S[n + '.' + s]['v'] for s in 'lr' for n in ('Pectoralis major', 'Serratus anterior', 'External abdominal oblique', 'Rectus abdominis') if S.find(n + '.' + s) in S.S])
    def front(v, x, zz, r):      # how far to the front a surface is, near x and z
        m = v[(np.hypot(v[:, 0] - x, v[:, 2] - zz) < r) & (v[:, 1] < .06)]; return m[:, 1].min() if len(m) else np.nan
    for s, sg in (('l', 1), ('r', -1)):
        blob('Labium majus.' + s, 'organ', [[[sg * .0125, -.040, .8010], [sg * .0140, -.022, .7915], .0068, .0066], [[sg * .0140, -.022, .7915], [sg * .0125, -.004, .7865], .0066, .0058], [[sg * .0125, -.004, .7865], [sg * .0070, .014, .7860], .0058, .0040]], squash=(.85, 1, 1), h=.0007)
        blob('Labium minus.' + s, 'organ', [[[sg * .0016, -.0375, .7985], [sg * .0042, -.027, .7925], .0016, .0021], [[sg * .0042, -.027, .7925], [sg * .0050, -.010, .7890], .0021, .0021], [[sg * .0050, -.010, .7890], [sg * .0028, .004, .7885], .0021, .0013]], squash=(.8, 1, 2.0), h=.0005)
        side = fs[(fs[:, 0] * sg > .05) & (fs[:, 0] * sg < .14) & (fs[:, 2] > 1.17) & (fs[:, 2] < 1.36) & (fs[:, 1] < 0)]; tip = side[side[:, 1].argmin()]; print('breast', s, 'nipple at', tip.round(3))
        # 18 lobes. Each lobe is a duct and a bunch of small lobules, between the skin and the chest wall.
        caps = []; start = tip + [0, .0100, 0]; rng = np.random.default_rng(4)
        for j in range(18):
            a = 2 * np.pi * j / 18; up = np.sin(a); out = np.cos(a); R = .050 + .012 * max(0, up) * max(0, out) - .007 * max(0, -out) - .004 * max(0, -up); last = start
            for k, f in enumerate((.30, .50, .70, .90)):
                x, zz = tip[0] + sg * out * R * f, tip[2] + up * R * f; y0, y1 = front(fs, x, zz, .009), front(chest, x, zz, .012)
                if not np.isfinite(y0 + y1): break
                gap = max(y1 - y0, .009); c = np.array([x, y0 + gap * .52, zz]); caps.append([last, c, .0016, .0016]); last = c; w = min(R * f * np.pi / 18 * 1.05, gap * .36, .0085)
                if k == 0: continue
                for _ in range(1 + k): o = rng.normal(size=3); o /= np.linalg.norm(o); q = c + o * w * .75 * [1, .8, 1]; caps.append([q, q + 1e-5, max(w * .72, .0024), max(w * .72, .0024)])
        blob('Mammary gland.' + s, 'organ', caps, h=.0011, join=.0012)
        # nipple and areola: a piece of the skin, a little in front of it
        d = np.linalg.norm(fs - tip, axis=1); dome = np.clip(1 - (d / .0055) ** 2, 0, 1); f = np.cross(fs[ft[:, 1]] - fs[ft[:, 0]], fs[ft[:, 2]] - fs[ft[:, 0]]); n = np.zeros_like(fs); [np.add.at(n, ft[:, i], f) for i in range(3)]; n /= np.linalg.norm(n, axis=1)[:, None] + 1e-15; g = np.linspace(0, 1, 9); th = np.linspace(0, 2 * np.pi, 28, endpoint=False); near = np.where(d < .035)[0]; nt = n[near][d[near] < .012].mean(0); nt /= np.linalg.norm(nt); e1 = np.cross(nt, [0, 0, 1]); e1 /= np.linalg.norm(e1); e2 = np.cross(nt, e1)
        from scipy.interpolate import RBFInterpolator; loc = (fs[near] - tip) @ np.stack([e1, e2, nt], 1); rb = RBFInterpolator(loc[:, :2], loc[:, 2], smoothing=1e-7); V = []; F = []
        for i, rr in enumerate(g):
            q = np.stack([np.cos(th), np.sin(th)], 1) * rr * .0165; hh = rb(q) + .0008 * (rr < .99) + .0052 * (1 / (1 + np.exp((rr * .0165 - .0048) / .0006))); V.append(tip + q[:, :1] * e1 + q[:, 1:] * e2 + hh[:, None] * nt)
        V = np.vstack(V); K = len(th)
        for i in range(len(g) - 1):
            for j in range(K): a, b, c, e = i * K + j, i * K + (j + 1) % K, (i + 1) * K + j, (i + 1) * K + (j + 1) % K; F += [[a, c, b], [b, c, e]]
        S['Nipple and areola.' + s] = dict(layer='organ', v=V, t=np.array(F), parent=None, own=1)

def line_mid(v, k):    # the middle of each ring of a tube with k sides
    n = (len(v) - 2) // k; c = v[:n * k].reshape(n, k, 3).mean(1); return np.vstack([np.repeat(c, k, 0), c[:1], c[-1:]])

def ear(S, blob, T, s, sg):
    # The inner ear: a snail of 2.5 turns, three half circles and the vestibule. Sizes are from general anatomy knowledge.
    A = np.array; st = S['Stapes.' + s]['v']; w = st[(st[:, 0] * sg).argmin()]; c = w + [-sg * .0030, .0010, -.0003]
    blob('Vestibule of inner ear.' + s, 'organ', [[c + [0, -.0012, -.0004], c + [0, .0016, .0008], .0018, .0020]], h=.0003, join=.001)
    d = A([sg * .55, -.80, -.15]); d /= np.linalg.norm(d); u = np.cross(d, [0, 0, 1]); u /= np.linalg.norm(u); q = np.cross(d, u); o = c + A([-sg * .0022, -.0052, -.0006]); a = np.linspace(0, 5 * np.pi, 80); r = .0040 * (1 - a / a[-1] * .78); P = o + r[:, None] * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * q) + d * (a / a[-1] * .0036)[:, None]
    snail(S, 'Cochlea.' + s, P, np.linspace(.00115, .00055, 80))
    for nm, e1, e2, r in (('Anterior semicircular canal', [sg * .70, -.70, 0], [0, 0, 1], .0032), ('Posterior semicircular canal', [sg * .70, .70, 0], [0, 0, 1], .0032), ('Lateral semicircular canal', [sg * .5, .87, .1], [sg * .87, -.5, .05], .0028)):
        e1, e2 = A(e1) / np.linalg.norm(e1), A(e2) / np.linalg.norm(e2); m = c + A([0, .0018, .0010]) + (e1 * r * .9 if e2[2] > .5 else (e1 + e2) * r * .55); a = np.linspace(-.35 * np.pi, 1.35 * np.pi, 40); P = m + r * (np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2) + ([0, 0, r * .55] if e2[2] > .5 else [0, 0, 0]); snail(S, nm + '.' + s, P, np.full(40, .00048))

def snail(S, name, Q, r, k=8):
    T = np.gradient(Q, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]; u = np.cross(T[0], [.3, .2, .9]); V = []; n = len(Q)
    for i in range(n):
        u = u - T[i] * (u @ T[i]); u /= np.linalg.norm(u); w = np.cross(T[i], u); V += [Q[i] + r[i] * (np.cos(a) * u + np.sin(a) * w) for a in 2 * np.pi * np.arange(k) / k]
    F = [f for i in range(n - 1) for j in range(k) for a, b, c, d in [(i * k + j, i * k + (j + 1) % k, (i + 1) * k + j, (i + 1) * k + (j + 1) % k)] for f in ([a, b, c], [b, d, c])]; V += [Q[0], Q[-1]]
    for j in range(k): F += [[n * k, (j + 1) % k, j], [n * k + 1, (n - 1) * k + j, (n - 1) * k + (j + 1) % k]]
    S[name] = dict(layer='organ', v=np.array(V), t=np.array(F), parent=None, own=1)
