# Finds the direction of the fibres of each muscle.
# Each muscle piece gets a height h: 0 at one end, 1 at the other end (the tendons are the ends, if the model has them).
# A fibre goes up this height. All points of one fibre get the same two numbers (m): the place where the fibre crosses the middle.
# The website draws a fine pattern from m, so the pattern runs along the fibres and becomes narrow at the tendons.
import re, numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.sparse.csgraph import connected_components, dijkstra
# Muscles where the shape does not show the direction. ring: round the trunk or a tube. slope: degrees below the horizontal, toward the front.
RING = {'Transversus abdominis': 0, 'External abdominal oblique': 48, 'Internal abdominal oblique': -45, 'External intercostal': 55, 'Internal intercostal': -55, 'Innermost intercostal': -55, 'Transversus thoracis': -40}
AXIS = {'Rectus abdominis': (0, 0, 1), 'Pyramidalis': (0, 0, 1), 'Omohyoid': None, 'Serratus anterior': 'pca'}
EYE = ('Orbital part of orbicularis oculi', 'Palpebral part of orbicularis oculi', 'Orbicularis oris', 'External anal sphincter')
def fibres(name, v, t, ten):
    "v points, t triangles (welded), ten = True for tendon triangles. Gives m (n x 2, metres) and w (n, 1 = tendon)."
    n = len(v); w = np.zeros(n); cnt = np.zeros(n)
    for k in range(3): np.add.at(w, t[:, k], ten.astype(float)); np.add.at(cnt, t[:, k], 1)
    w = w / np.maximum(cnt, 1); m = np.zeros((n, 2)); side = 1 if v[:, 0].mean() >= 0 else -1
    for k, a in RING.items():
        if k in name:
            cy = .0; th = np.arctan2(v[:, 0], -(v[:, 1] - cy)); r = np.hypot(v[:, 0], v[:, 1] - cy); s = np.abs(th) * np.median(r); c, q = np.cos(np.radians(a)), np.sin(np.radians(a))
            return np.stack([v[:, 2] * c - s * q, r], 1), w     # s grows to the back, so a fibre that goes down to the front keeps z*c - s*q
    if any(name.startswith(k) for k in EYE):
        ax = 2 if 'anal' in name else 1; o = [i for i in range(3) if i != ax]; c = (v.min(0) + v.max(0)) / 2; c = c if 'oris' not in name else np.array([0, c[1], c[2]])
        d = (v - c)[:, o]; return np.stack([np.hypot(d[:, 0], d[:, 1]), v[:, ax]], 1), w
    e = np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); e = np.unique(np.sort(e, 1), axis=0); L = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1) + 1e-7
    G = coo_matrix((np.r_[L, L], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr(); nc, lab = connected_components(G, directed=False)
    et = e[(w[e[:, 0]] > .99) & (w[e[:, 1]] > .99)]; plab = connected_components(coo_matrix((np.ones(len(et)), (et[:, 0], et[:, 1])), shape=(n, n)), directed=False)[1]
    axis = next((a for k, a in AXIS.items() if k in name), 0)
    for c in range(nc):
        I = np.where(lab == c)[0]
        if len(I) < 12: continue
        x = v[I] - v[I].mean(0); U = np.linalg.svd(x[::max(1, len(I) // 3000)], full_matrices=False)[2]; ax = np.array(axis, float) if isinstance(axis, tuple) else U[0]; p = x @ ax
        A = B = None
        if not isinstance(axis, tuple) and axis != 'pca':
            J = I[w[I] > .99]; ids = [J[plab[J] == b] for b in np.unique(plab[J])]; ids = [b for b in ids if len(b) > max(5, .004 * len(I))]
            if len(ids) >= 2:
                C = np.array([v[b].mean(0) for b in ids]); D = np.linalg.norm(C[:, None] - C[None], axis=2); a, b = np.unravel_index(D.argmax(), D.shape); near = D[a] < D[b]; A = np.concatenate([ids[k] for k in range(len(ids)) if near[k]]); B = np.concatenate([ids[k] for k in range(len(ids)) if not near[k]])
            elif len(ids) == 1:
                A = ids[0]; d = dijkstra(G, indices=A, min_only=True)[I]; B = I[d > np.quantile(d, .9)]
        if A is None: A, B = I[p <= np.quantile(p, .05)], I[p >= np.quantile(p, .95)]
        pos = -np.ones(n, int); pos[I] = np.arange(len(I)); ee = e[lab[e[:, 0]] == c]; a, b = pos[ee[:, 0]], pos[ee[:, 1]]; l = np.linalg.norm(v[ee[:, 0]] - v[ee[:, 1]], axis=1) + 1e-5; k = len(I)
        W = coo_matrix((np.r_[1 / l, 1 / l], (np.r_[a, b], np.r_[b, a])), shape=(k, k)).tocsr(); fix = np.zeros(k, bool); h = np.zeros(k); fix[pos[A]] = fix[pos[B]] = True; h[pos[B]] = 1; fr = ~fix
        Lp = diags(np.asarray(W.sum(1)).ravel()) - W; h[fr] = spsolve(Lp[fr][:, fr].tocsc(), -Lp[fr][:, fix] @ h[fix])
        # inside a tendon the height goes on by distance from the muscle
        for J, s in ((pos[A], -1), (pos[B], 1)):
            edge = np.setdiff1d(np.unique(np.r_[a[fr[b]], b[fr[a]]]), np.where(fr)[0]); edge = np.intersect1d(edge, J)
            if len(edge): d = dijkstra(G[I][:, I], indices=edge, min_only=True)[J]; h[J] += s * d * 3
        q = v[I].copy(); mid = np.median(h[fr]) if fr.any() else .5; mid = min(.7, max(.3, mid))
        band = np.zeros(k, bool); lo = h < mid; x_ = lo[a] != lo[b]; band[a[x_]] = band[b[x_]] = True; val = np.full((k, 3), np.nan); val[band] = q[band]
        up = np.r_[a, b], np.r_[b, a]; dh = h[up[0]] - h[up[1]]; ll = np.r_[l, l]
        for s in (1, -1):
            ok = s * dh > 0; r, u, g = up[0][ok], up[1][ok], ((s * dh[ok]) / ll[ok]); g = g / np.maximum.reduceat(np.r_[g[np.argsort(r, kind='stable')], 0], np.r_[np.searchsorted(np.sort(r), np.arange(k)).clip(0, len(g))])[r] if len(g) else g
            g = np.nan_to_num(g, nan=0, posinf=0).clip(0, 1) ** 4 + 1e-9; M = coo_matrix((g, (r, u)), shape=(k, k)).tocsr(); S = [i for i in np.argsort(s * h) if s * (h[i] - mid) >= 0 and not band[i]]
            for i in S:
                j = M.indices[M.indptr[i]:M.indptr[i + 1]]; g_ = M.data[M.indptr[i]:M.indptr[i + 1]]; good = ~np.isnan(val[j, 0]); j, g_ = j[good], g_[good]
                val[i] = (val[j] * g_[:, None]).sum(0) / g_.sum() if len(j) else q[i]
        Wn = diags(1 / np.asarray(W.sum(1)).ravel()) @ W
        for _ in range(3): val = .5 * val + .5 * (Wn @ val)
        y = val - val.mean(0); Z = np.linalg.svd(y[::max(1, k // 3000)], full_matrices=False)[2][:2]; m[I] = y @ Z.T + c * .037
    return m, w
