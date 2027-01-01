// Draws the body. It knows shapes, light and the camera. It knows no anatomy.
const Body = (() => {
  const W = 64, LAYERS = ['artery', 'vein', 'nerve', 'lymph', 'bone', 'organ', 'muscle', 'joint', 'fascia', 'bursa', 'skin', 'attach'], TUBES = LAYERS.slice(0, 4);
  const COLOR = { artery: ['#e0202c', '#ff5a4d'], vein: ['#2358d8', '#5c95ff'], nerve: ['#f0b90c', '#ffe05c'], lymph: ['#2fae4e', '#7bea8c'], bone: ['#cfc4a8', '#efe7d2'], organ: ['#c98a8a', '#f0c0b8'], muscle: ['#c4473f', '#f0957a'], joint: ['#c9d6e2', '#eef5fa'], fascia: ['#d9c9a8', '#f7ecd2'], bursa: ['#58b4cf', '#b9ecf7'], skin: ['#cfa183', '#f0cdb4'], attach: ['#d8434e', '#ffffff'] };
  let parts, data, gl, scene, cam, el, H = 1, WD = 1, ratio = 1, dirty = true, meshes = {}, texA, texB, now, goal, picks, pickRT, pickBuf, lastT = 0, slow = 0, inset = { l: 0, r: 0, t: 0, b: 0 }, shift = { x: 0, y: 0 };
  const V3 = (...a) => new THREE.Vector3(...a), view = { t: V3(0, 0, .86), yaw: 0, pitch: .04, d: 4 }; let fly = null, spin = { x: 0, y: 0 }, onDraw = () => { }, flowing = false;
  const uni = { uA: { value: null }, uB: { value: null }, uD: { value: null }, uT: { value: null }, uLo: { value: V3() }, uSize: { value: 1 }, uPx: { value: .001 }, uTime: { value: 0 }, uStage: { value: new THREE.Color('#1c3160') }, uCalm: { value: 0 }, uM: { value: null }, uPiv: { value: V3() }, uAx: { value: V3(1, 0, 0) }, uOut: { value: V3(0, 0, -1) }, uSlide: { value: V3() }, uTurn: { value: 0 }, uCut: { value: new THREE.Vector4(0, 0, 1, 9) }, uCutOn: { value: 0 }, uBa: { value: V3(-9, -9, -9) }, uBb: { value: V3(9, 9, 9) }, uDeep: { value: 9 } };

  const VERT = `attribute vec4 pos; attribute vec4 nor; attribute vec2 fib; attribute float sid; uniform sampler2D uA,uB,uD,uM; uniform vec3 uLo,uPiv,uAx,uOut,uSlide; uniform float uTurn; uniform float uSize,uPx,uWant,uMin,uDir;
  varying vec3 vN,vP,vW; varying vec4 vA,vB,vD; varying vec2 vM; varying float vF,vId;
  void main(){ ivec2 c=ivec2(int(sid+.5)%${W},int(sid+.5)/${W}); vA=texelFetch(uA,c,0); vB=texelFetch(uB,c,0); vD=texelFetch(uD,c,0); vId=sid; vM=fib*1e-4; vF=pos.w/65535.*(uMin>0.?2.6:1.);
    if(abs(vA.a-uWant)>.2){ gl_Position=vec4(2.,2.,2.,1.); return; }
    vec3 n=vec3(nor.xy,1.-abs(nor.x)-abs(nor.y)); if(n.z<0.) n.xy=(1.-abs(n.yx))*vec2(n.x<0.?-1.:1.,n.y<0.?-1.:1.); n=normalize(n);
    vec3 p=uLo+pos.xyz/65535.*uSize;
    if(uTurn!=0.){ vec4 j=texelFetch(uM,c,0); vec3 q=p-uPiv; float k=j.r*mix(1.,smoothstep(-.5,.5,dot(q,uOut)/max(.001,j.b*.2)),step(.5,j.g)), a=uTurn*k, s=sin(a), o=cos(a); p=uPiv+uSlide*k*abs(uTurn)+q*o+cross(uAx,q)*s+uAx*dot(uAx,q)*(1.-o); n=n*o+cross(uAx,n)*s+uAx*dot(uAx,n)*(1.-o); }
    vec4 m=viewMatrix*vec4(p,1.); float thin=uMin*uPx*-m.z*(1.+vA.g*.9); p+=n*max(0.,thin-(nor.z+1.)*.004)*step(.01,uMin);
    m=viewMatrix*vec4(p,1.); vP=m.xyz; vW=p; vN=mat3(viewMatrix)*n; gl_Position=projectionMatrix*m;
  #ifdef SKIN
    m.z+=.008; vec4 q=projectionMatrix*m; gl_Position.z=q.z/q.w*gl_Position.w;   // the skin is always in front of a part that touches it
  #endif
  }`;
  // TUBE: vessels and nerves, with flow. MUSCLE: fibres and tendons. Other: bones and organs, with dark hollows.
  const FRAG = `precision highp float; uniform sampler2D uT; uniform vec3 uC1,uC2,uStage; uniform vec4 uCut; uniform vec3 uBa,uBb; uniform float uCutOn,uDeep; uniform float uPx; uniform float uTime,uGlass,uDir,uXray,uCalm; varying vec3 vN,vP,vW; varying vec4 vA,vB,vD; varying vec2 vM; varying float vF,vId;
  void main(){ float cut=dot(vW,uCut.xyz)-uCut.w; if(uCutOn>.5&&(cut>0.||any(lessThan(vW,uBa))||any(greaterThan(vW,uBb))||(cut<-uDeep&&(gl_FrontFacing||SHEETS)))) discard; vec3 n=normalize(vN),v=normalize(-vP); float dn=dot(n,v); if(dn<0.) n=gl_FrontFacing&&dn>-.6?normalize(n-v*(dn-.02)):-n; vec3 l=normalize(vec3(-.45,.75,.6)), c, h2; float shine, hol=1., g=vA.g, pulse=0.;
  #ifdef MUSCLE
    vec4 t1=texture2D(uT,vM/.036), t2=texture2D(uT,vM/.0135+.37); float ten=smoothstep(.3,.8,vF), H=t1.r*.62+t2.g*.38;
    vec3 px=dFdx(vP),py=dFdy(vP),r1=cross(py,n),r2=cross(n,px); float det=dot(px,r1); vec3 gr=sign(det)*(dFdx(H)*r1+dFdy(H)*r2); n=normalize(abs(det)*n-gr*mix(.0011,.0004,ten)+n*1e-12);
    c=mix(vD.rgb*.60,vD.rgb*1.16,smoothstep(.18,.78,H)); c=mix(c,vec3(.80,.55,.47),t1.b*.42); c=mix(c,mix(vec3(.74,.68,.58),vec3(.95,.91,.82),H),ten); h2=c; shine=mix(.05,.16,ten);
  #elif defined(TUBE)
    c=mix(uC1,uC2,.12+.25*max(0.,dot(n,l))); h2=uC2; shine=.30;
  #else
    c=vD.rgb; h2=mix(c,vec3(1.),.25); shine=vD.a*.5; hol=1.-smoothstep(.47,.95,vF)*.62; c=mix(c,c*c*vec3(1.05,.86,.84),smoothstep(.48,.9,vF)*.7); float mo=texture2D(uT,vW.xz/.09+vW.y*4.).r*.5+texture2D(uT,vW.xz/.021+vW.y*9.).r*.5; c*=.93+.14*mo;
  #endif
    c=mix(c,vB.rgb,vB.a*VTINT); float f=1.-max(0.,dot(n,v)), d=max(0.,dot(n,l)), w=(d*.66+.40+.16*n.y+.10*max(0.,dot(n,normalize(vec3(.8,.1,.4)))))*hol, s=pow(max(0.,dot(n,normalize(l+v))),26.);
    vec3 k=c*w+vec3(1.,.96,.92)*s*shine+mix(vec3(.10,.16,.34),h2,.35)*pow(f,3.)*.30;
    k=mix(k,k*1.12+c*.16,g);
  #ifdef TUBE
    float q=fract(vF*7.-uTime*uDir*.75); pulse=smoothstep(.0,.12,q)*smoothstep(.5,.12,q); k+=vA.b*mix(pulse,.35,uCalm)*(vec3(.75,.72,.6)+c*.5)*.62;
  #endif
    float a=1.;
    if(uGlass>.5){ a=mix(.10,.62,pow(f,1.8))*(1.-vA.r*.72); a=mix(a,.82,g); k=mix(h2*(.72+.4*d),k,max(g,vB.a)); }
    
  #ifdef SHEET
    if(uGlass>.5){ a=mix(.24,.85,pow(f,1.3))*(1.-vA.r*.72); a=min(.9,a*(1.+g*.9)); k=c*(.55+.6*d)+.06; } else
  #else
    if(uGlass<.5)
  #endif
     k=mix(k,mix(uStage,vec3(dot(k,vec3(.33))),.25)+.05*d,vA.r*.86);
    if(uXray>.5){ if(g<.3) discard; a=.42*g; k=c*.85+.15; k+=vA.b*mix(pulse,.35,uCalm)*.5; }
    // A cut part looks full: its inside is painted flat, with a light rim at the level of the cut.
    if(uCutOn>.5&&uGlass<.5&&uXray<.5){ float nz=abs(dot(n,mat3(viewMatrix)*uCut.xyz)), band=min(.03,uPx*-vP.z*1.5/(nz/sqrt(max(.0004,1.-nz*nz))+.2));
  #ifdef SHEET
  #ifdef SKIN
      discard;   // section() draws the skin of a cut
  #endif
      if(cut>-band){ k=SHEET; } else k*=.55;
  #else
      if(!gl_FrontFacing){ float e=fract(sin(floor(vId+.5)*12.9898)*43758.5453)-.5; vec3 b=c*(1.02+.16*e);
  #ifdef MUSCLE
        b=vD.rgb*(1.06+.22*e)*(.88+.24*texture2D(uT,vW.xy/.012+vW.z*3.).r);
  #endif
        k=mix(b,b*b*vec3(1.1,.9,.85),.12); k=mix(k,vec3(1.,.95,.86),smoothstep(-.0011,-.0005,cut)*.75); k=mix(k,k*1.25+.05,g); } else k*=mix(1.,DEEP,smoothstep(.001,.03,-cut));
  #endif
    }
    gl_FragColor=vec4(k,a); }`;
  // A small picture of soft spots. Seen across a fibre bundle, it looks like cut fibres; along the bundle it makes long lines.
  function grain() {
    const N = 256, out = new Uint8Array(N * N * 4); let seed = 7; const rnd = () => (seed = seed * 16807 % 2147483647) / 2147483647, f = cells => { const g = Array.from({ length: cells * cells }, rnd), sm = x => x * x * (3 - 2 * x); return (x, y) => { x = x / N * cells; y = y / N * cells; const i = x | 0, j = y | 0, u = sm(x - i), v = sm(y - j), at = (a, b) => g[(b % cells) * cells + a % cells]; return (at(i, j) * (1 - u) + at(i + 1, j) * u) * (1 - v) + (at(i, j + 1) * (1 - u) + at(i + 1, j + 1) * u) * v } }, a = f(15), b = f(30), c = f(17), e = f(24);
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { const o = (y * N + x) * 4, r = a(x, y) * .7 + b(x, y) * .3, z = Math.max(0, 1 - Math.abs(c(x, y) - .5) * 14); out[o] = r * 255; out[o + 1] = e(x, y) * 255; out[o + 2] = z * 255; out[o + 3] = 255 }
    const t = new THREE.DataTexture(out, N, N, THREE.RGBAFormat); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearMipmapLinearFilter; t.generateMipmaps = true; t.anisotropy = Math.min(4, gl.capabilities.getMaxAnisotropy()); t.needsUpdate = true; return t }
  const PICK = `precision highp float; varying float vId; varying vec3 vW; uniform vec4 uCut; uniform vec3 uBa,uBb; uniform float uCutOn; void main(){ if(uCutOn>.5&&(dot(vW,uCut.xyz)>uCut.w||any(lessThan(vW,uBa))||any(greaterThan(vW,uBb)))) discard;  float i=floor(vId+.5)+1.; gl_FragColor=vec4(mod(i,256.)/255.,floor(i/256.)/255.,0.,1.); }`;

  function unpack(buf, meta) {   // the opposite of tools/2-pack.mjs. A right part that mirrors a left part is made here.
    const u = new Uint8Array(buf), I = meta.parts, own = I.filter(p => p[13] < 0), sum = (a, k) => a.reduce((s, p) => s + p[k], 0), isM = p => p[2] == 'muscle', nv = sum(own, 4), nt = sum(own, 5), nm = sum(own.filter(isM), 4); let at = 0;
    const planes = (Out, count, comp, bytes) => { const total = count * comp, out = new Out(total); let o = 0; const h = bytes == 1 ? 24 : 16; for (let c = 0; c < comp; c++) { let last = 0; for (let i = 0; i < count; i++, o++) { let d = u[at + o]; if (bytes == 2) d |= u[at + total + o] << 8; d = (d >>> 1) ^ -(d & 1); last = bytes == 1 ? (last + d) << h >> h : (last + d) & 65535; out[i * comp + c] = last } } at += total * bytes; return out };
    const a = { pos: planes(Uint16Array, nv, 4, 2), nor: planes(Int8Array, nv, 2, 1), idx: planes(Uint16Array, nt * 3, 1, 2), fib: planes(Int16Array, nm, 2, 2) };
    const V = sum(I, 4), T = sum(I, 5), r = { pos: new Uint16Array(V * 4), nor: new Int8Array(V * 2), idx: new Uint16Array(T * 3), fib: new Int16Array(sum(I.filter(isM), 4) * 2) }, from = []; let sv = 0, st = 0, sm = 0, v = 0, t = 0, m = 0; const X = Math.round(-2 * meta.lo[0] * 65535 / meta.size);
    I.forEach((p, i) => { const M = p[13], q = M < 0 ? from[i] = [sv, st, sm] : from[M], n = p[4], k = p[5] * 3; if (M < 0) { sv += n; st += k; if (isM(p)) sm += n }
      r.pos.set(a.pos.subarray(q[0] * 4, (q[0] + n) * 4), v * 4); r.nor.set(a.nor.subarray(q[0] * 2, (q[0] + n) * 2), v * 2); r.idx.set(a.idx.subarray(q[1], q[1] + k), t); if (isM(p)) { r.fib.set(a.fib.subarray(q[2] * 2, (q[2] + n) * 2), m * 2); m += n }
      if (M >= 0) { for (let j = v; j < v + n; j++) { r.pos[j * 4] = X - r.pos[j * 4]; if (p[14]) r.pos[j * 4 + 3] = Math.max(0, Math.min(65535, r.pos[j * 4 + 3] + p[14])); r.nor[j * 2] = -r.nor[j * 2] } for (let j = t; j < t + k; j += 3) { const z = r.idx[j]; r.idx[j] = r.idx[j + 1]; r.idx[j + 1] = z } } v += n; t += k });
    return r }
  function build() {
    const raw = data.raw, info = data.meta.parts; let v = 0, t = 0; const at = info.map(p => { const r = [v, t]; v += p[4]; t += p[5] * 3; return r });
    data.at = at; uni.uLo.value.set(...data.meta.lo); uni.uSize.value = data.meta.size;
    for (const layer of LAYERS) {
      const lift = layer == 'attach' ? { polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -8 } : {}, ids = info.map((p, i) => i).filter(i => info[i][2] == layer), a = ids[0], b = ids[ids.length - 1], v0 = at[a][0], v1 = at[b][0] + info[b][4], t0 = at[a][1], t1 = at[b][1] + info[b][5] * 3;
      const nor = new Int8Array((v1 - v0) * 4), sid = new Uint16Array(v1 - v0), idx = new Uint32Array(t1 - t0);
      for (const i of ids) { const [pv, pt] = at[i], r = Math.min(127, Math.round(info[i][6] / 1e5 / .004 * 127 - 127)); for (let k = pv; k < pv + info[i][4]; k++) { nor[(k - v0) * 4] = raw.nor[k * 2]; nor[(k - v0) * 4 + 1] = raw.nor[k * 2 + 1]; nor[(k - v0) * 4 + 2] = Math.max(-127, r); sid[k - v0] = i } for (let k = pt; k < pt + info[i][5] * 3; k++) idx[k - t0] = raw.idx[k] + pv - v0 }
      const g = new THREE.BufferGeometry(); g.setAttribute('pos', new THREE.BufferAttribute(raw.pos.subarray(v0 * 4, v1 * 4), 4)); g.setAttribute('nor', new THREE.BufferAttribute(nor, 4, true)); g.setAttribute('sid', new THREE.BufferAttribute(sid, 1)); if (layer == 'muscle') g.setAttribute('fib', new THREE.BufferAttribute(raw.fib, 2)); g.setIndex(new THREE.BufferAttribute(idx, 1)); g.boundingSphere = new THREE.Sphere(V3(0, 0, .85), 3);
      const tube = TUBES.includes(layer), dir = { artery: 1, nerve: 1, vein: -1, lymph: -1 }[layer] || 0;
      const mat = (want, extra = {}, u = {}) => new THREE.ShaderMaterial({ defines: { SHEETS: tube || layer == 'fascia' || layer == 'skin' ? 'true' : 'false', DEEP: layer == 'muscle' || layer == 'bone' ? '.62' : '.45', VTINT: layer == 'muscle' ? '(1.-.75*ten)' : '1.', ...(tube ? { TUBE: 1 } : layer == 'muscle' ? { MUSCLE: 1 } : { fascia: { SHEET: 'vec3(1.,.86,.42)' }, skin: { SHEET: 'vec3(.96,.78,.66)', SKIN: 1 }, bursa: { SHEET: 'vec3(.45,.86,1.)' } }[layer] || {}) }, vertexShader: VERT, fragmentShader: FRAG, side: tube ? THREE.FrontSide : THREE.DoubleSide, uniforms: { ...uni, uC1: { value: new THREE.Color(COLOR[layer][0]) }, uC2: { value: new THREE.Color(COLOR[layer][1]) }, uWant: { value: want }, uMin: { value: layer == 'lymph' ? 1.3 : tube ? .75 : 0 }, uDir: { value: dir }, uGlass: { value: 0 }, uXray: { value: 0 }, ...u }, ...extra });
      const add = (m, order, key) => { const o = new THREE.Mesh(g, m); o.position.set(0, 0, 0); o.frustumCulled = false; o.renderOrder = order; scene.add(o); (meshes[layer] ||= {})[key] = o };
      add(mat(1, lift), 1, 'solid');
      if (tube) add(mat(1, { transparent: true, depthWrite: false, depthFunc: THREE.GreaterDepth }, { uXray: { value: 1 } }), 9, 'xray');
      else { const n = { organ: 3, bone: 4, muscle: 5, joint: 6, bursa: 6.2, fascia: 7, skin: 8, attach: 6.4 }[layer]; add(mat(.5, { colorWrite: false }, {}), n, 'pre'); add(mat(.5, { transparent: true, depthWrite: false, depthFunc: THREE.LessEqualDepth }, { uGlass: { value: 1 } }), n + .1, 'glass') }
      const pm = w => new THREE.ShaderMaterial({ defines: layer == 'skin' ? { SKIN: 1 } : {}, vertexShader: VERT, fragmentShader: PICK, side: THREE.DoubleSide, uniforms: { ...uni, uWant: { value: w }, uMin: { value: tube ? .75 : 0 }, uDir: { value: 0 } } });
      meshes[layer].p1 = pm(1); meshes[layer].p5 = pm(.5);
    }
    // some points on each part, for labels and for the camera
    data.spots = info.map((p, i) => { const [pv] = at[i], n = p[4], out = [], want = TUBES.includes(p[2]) ? 9 : 1; if (want == 1 || p[11] == p[10]) return [V3(...p[7])]; for (let k = 0; k < want; k++) { const f = p[10] + (p[11] - p[10]) * (k + .5) / want; let best = 0, bd = 1e9; for (let j = 0; j < n; j++) { const d = Math.abs(raw.pos[(pv + j) * 4 + 3] - f); if (d < bd) { bd = d; best = j } } const o = (pv + best) * 4; out.push(V3(raw.pos[o], raw.pos[o + 1], raw.pos[o + 2]).multiplyScalar(data.meta.size / 65535).add(uni.uLo.value)) } return out });
  }
  // The point on a part at a height (z), or at its end nearest to the heart or the brain (no z).
  function spot(i, z) { const k = i + ':' + z, C = data.found ||= {}; if (C[k]) return C[k]; const p = parts[i], a = data.raw.pos, S = data.meta.size / 65535, lo = data.meta.lo, at = data.at[i][0], m = [0, 0, 0]; let n = 0, best = 1e9, near = 0; const off = j => z === undefined ? Math.abs(a[(at + j) * 4 + 3] - p[10]) * 2.6 / 65535 : Math.abs(a[(at + j) * 4 + 2] * S + lo[2] - z); for (let j = 0; j < p[4]; j++) { const d = off(j); if (d < best) { best = d; near = j } } const c = [0, 1, 2].map(q => a[(at + near) * 4 + q]); for (let j = 0; j < p[4]; j++) if (off(j) < best + .006 && Math.hypot(...[0, 1, 2].map(q => a[(at + j) * 4 + q] - c[q])) * S < .012) { n++; for (let q = 0; q < 3; q++) m[q] += a[(at + j) * 4 + q] } return C[k] = V3(...m.map((v, q) => v / n * S + lo[q])) }
  // Some points of a part, as [x, y, z], for quick measures.
  function dots(i, n) { const p = parts[i], a = data.raw.pos, S = data.meta.size / 65535, lo = data.meta.lo, at = data.at[i][0], m = Math.min(n, p[4]), r = []; for (let k = 0; k < m; k++) { const o = (at + Math.floor(k * p[4] / m)) * 4; r.push([a[o] * S + lo[0], a[o + 1] * S + lo[1], a[o + 2] * S + lo[2]]) } return r }
  function start(canvas, d) {
    el = canvas; data = d; parts = d.meta.parts; gl = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, stencil: true, powerPreference: 'high-performance' }); gl.setClearColor(0, 0); scene = new THREE.Scene(); scene.autoUpdate = false; cam = new THREE.PerspectiveCamera(24, 1, .05, 20); cam.up.set(0, 0, 1);
    const n = W * Math.ceil(parts.length / W); now = new Float32Array(n * 8); goal = new Float32Array(n * 8); const mk = () => { const t = new THREE.DataTexture(new Uint8Array(n * 4), W, n / W, THREE.RGBAFormat); t.needsUpdate = true; return t }; texA = uni.uA.value = mk(); texB = uni.uB.value = mk(); uni.uM.value = mk(); const look = uni.uD.value = mk(), px = look.image.data; parts.forEach((p, i) => { const [hex, shine] = d.look(p), c = parseInt(hex.slice(1), 16); px.set([c >> 16, c >> 8 & 255, c & 255, shine * 255], i * 4) }); uni.uT.value = grain();
    pickRT = new THREE.WebGLRenderTarget(41, 41); pickBuf = new Uint8Array(41 * 41 * 4); build(); ratio = Math.min(devicePixelRatio || 1, 2); resize(); addEventListener('resize', resize); input(); requestAnimationFrame(loop);
    canvas.addEventListener('webglcontextlost', e => e.preventDefault()); canvas.addEventListener('webglcontextrestored', () => { dirty = true });
  }
  function resize() { WD = el.clientWidth || innerWidth; H = el.clientHeight || innerHeight; gl.setPixelRatio(ratio); gl.setSize(WD, H, false); cam.aspect = WD / H; place(true); dirty = true }
  // The free part of the screen (not below a panel) is the centre of the picture.
  function place(jump) { const x = (inset.r - inset.l) / 2, y = (inset.b - inset.t) / 2; if (jump) shift = { x, y }; goalShift = { x, y }; dirty = true } let goalShift = { x: 0, y: 0 };
  // Each part has 8 numbers: dim, glow, flow, shown | tint r g b, amount
  function set(fn) { const layersOn = {}; for (let i = 0; i < parts.length; i++) { const s = fn(i) || {}, o = i * 8; goal[o] = (s.dim || 0) * 255; goal[o + 1] = (s.glow || 0) * 255; goal[o + 2] = (s.flow || 0) * 255; const show = { solid: 255, glass: 128, off: 0 }[s.show || 'solid']; goal[o + 3] = now[o + 3] = show; const t = s.tint; if (t) { goal[o + 4] = t[0]; goal[o + 5] = t[1]; goal[o + 6] = t[2]; goal[o + 7] = 255; if (now[o + 7] < 8) { now[o + 4] = t[0]; now[o + 5] = t[1]; now[o + 6] = t[2] } } else goal[o + 7] = 0; const L = layersOn[parts[i][2]] ||= {}; L[show] = 1; if (s.glow) L.glow = 1; if (s.flow) L.flow = 1 }
    flowing = false; for (const l of LAYERS) { const m = meshes[l], on = layersOn[l]; m.solid.visible = !!on[255]; if (m.xray) m.xray.visible = !!on.glow; if (m.pre) m.pre.visible = m.glass.visible = !!on[128]; flowing ||= !!on.flow } moving = true; dirty = true }
  let moving = true;
  function blend(dt) { if (!moving) return; const k = 1 - Math.exp(-dt * 9), a = texA.image.data, b = texB.image.data; let far = 0; for (let i = 0; i < goal.length; i++) { const d = goal[i] - now[i]; if (d > .6 || d < -.6) { now[i] += d * k; far = 1 } else now[i] = goal[i]; const p = i >> 3, c = i & 7; c < 4 ? a[p * 4 + c] = now[i] : b[p * 4 + c - 4] = now[i] } texA.needsUpdate = texB.needsUpdate = true; moving = !!far; dirty = true }
  // Moves a joint. o: { c: centre, a: axis, out: direction away from the body, slide, w(i): how much part i goes with the bone (0 to 1), or [1, width in m] for a soft part that bends }. turnTo(): degrees.
  let turnGoal = 0, joint = null; const RAD = Math.PI / 180;
  function pose(o) { joint = o; if (!o) { turnGoal = uni.uTurn.value = 0; dirty = true; return } uni.uPiv.value.set(...o.c); uni.uAx.value.set(...o.a).normalize(); uni.uOut.value.set(...(o.out || [0, 0, -1])).normalize(); uni.uSlide.value.set(...(o.slide || [0, 0, 0])); const a = uni.uM.value.image.data; for (let i = 0; i < parts.length; i++) { const w = o.w(i), b = Array.isArray(w); a[i * 4] = (b ? w[0] : w) * 255; a[i * 4 + 1] = b ? 255 : 0; a[i * 4 + 2] = b ? Math.min(255, w[1] / .2 * 255) : 0 } uni.uM.value.needsUpdate = true; dirty = true }
  function turnTo(deg, now) { turnGoal = deg * RAD; if (now || uni.uCalm.value) uni.uTurn.value = turnGoal; dirty = true }
  // Cuts the body with a flat plane. n: the side that goes away, d: the place of the plane. Without n the body is full again.
  // The cut edge of skin and fascia, as a line of one width, and fat in each gap inside the skin. The fat lies behind all other parts.
  const edge = [], BOX = 'uniform vec3 uBa,uBb; varying vec3 vW;', OUT = 'if(any(lessThan(vW,uBa))||any(greaterThan(vW,uBb))) discard;', VW = z => `varying vec3 vW; void main(){ vW=position; gl_Position=projectionMatrix*viewMatrix*vec4(position,1.);${z} }`;
  function outline(i, ax, at, big = 9) { const p = parts[i], a = data.raw.pos, S = data.meta.size / 65535, lo = data.meta.lo, [v0, t0] = data.at[i], ix = data.raw.idx, q = [], ids = [], g = (k, c) => a[(v0 + k) * 4 + c] * S + lo[c]; for (let t = t0; t < t0 + p[5] * 3; t += 3) { let s = 0, z = 0, m = []; for (let e = 0; e < 3; e++) { const A = ix[t + e], B = ix[t + (e + 1) % 3], x = g(A, ax) - at, y = g(B, ax) - at; if (x < 0 == y < 0) continue; const f = x / (x - y); const k = [0, 1, 2].map(c => c == ax ? at : g(A, c) + (g(B, c) - g(A, c)) * f); if (x < 0) s = k; else z = k; m.push(A < B ? A * 1e6 + B : B * 1e6 + A) } if (s && z) { q.push(s, z); ids.push(m) } }
    if (big > 8) return q;   // a cut of a limb: leave out each line that is longer than the limb (the trunk)
    const up = new Map(), root = k => { let r = k; while (up.has(r) && up.get(r) != r) r = up.get(r); up.set(k, r); return r }, B = new Map(); ids.forEach(([a, b]) => up.set(root(a), root(b)));
    ids.forEach(([a], j) => { const r = root(a), b = B.get(r) || [[9, 9, 9], [-9, -9, -9]]; B.set(r, b); for (const P of [q[2 * j], q[2 * j + 1]]) for (let c = 0; c < 3; c++) { b[0][c] = Math.min(b[0][c], P[c]); b[1][c] = Math.max(b[1][c], P[c]) } });
    return ids.flatMap(([a], j) => { const b = B.get(root(a)); return b[1].some((x, c) => x - b[0][c] > big) ? [] : [q[2 * j], q[2 * j + 1]] }) }
  function section(list, ax, n, size) {
    for (const m of edge.splice(0)) { scene.remove(m); m.geometry.dispose(); m.material.dispose() } dirty = true; if (!list) return; const [u, v] = [0, 1, 2].filter(k => k != ax), up = k => k == ax ? n[ax] * .0003 : 0;
    const add = (pos, order, o) => { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); const m = new THREE.Mesh(g, new THREE.ShaderMaterial({ side: THREE.DoubleSide, ...o })); m.frustumCulled = false; m.renderOrder = order; scene.add(m); m.updateMatrixWorld(true); edge.push(m) };
    for (const { q, color, w, fat } of list) { if (!q.length) continue; const pos = [], W = size * w / 2, lo = uni.uBa.value.toArray(), hi = uni.uBb.value.toArray();
      // Turns of the line round a point: 0 = outside the skin.
      const turns = (X, Y) => { let t = 0; for (let j = 0; j < q.length; j += 2) { const A = q[j], B = q[j + 1], a = A[v] <= Y; if (a == (B[v] <= Y)) continue; if (A[u] + (Y - A[v]) / (B[v] - A[v]) * (B[u] - A[u]) > X) t += a ? 1 : -1 } return t };
      for (let i = 0; i < q.length; i += 2) { const A = q[i], B = q[i + 1]; let x = B[u] - A[u], y = B[v] - A[v]; const L = Math.hypot(x, y); if (L < 1e-7) continue; const X = (A[u] + B[u]) / 2, Y = (A[v] + B[v]) / 2; if (X < lo[u] - .02 || X > hi[u] + .02 || Y < lo[v] - .02 || Y > hi[v] + .02) continue; if (fat && turns(X - y / L * .0006, Y + x / L * .0006) && turns(X + y / L * .0006, Y - x / L * .0006)) continue;   // a skin line inside the body is not skin
        x *= W / L; y *= W / L; const c = (P, e, s) => { const r = [0, 0, 0]; r[ax] = P[ax] + up(ax); r[u] = P[u] + x * e * .6 - y * s; r[v] = P[v] + y * e * .6 + x * s; return r }, a = c(A, -1, -1), b = c(A, -1, 1), d = c(B, 1, -1), e = c(B, 1, 1); pos.push(...a, ...b, ...d, ...d, ...b, ...e) }
      add(pos, 54, { uniforms: { uBa: uni.uBa, uBb: uni.uBb, uC: { value: new THREE.Color(color) } }, vertexShader: VW(''), fragmentShader: `precision highp float; uniform vec3 uC; ${BOX} void main(){ ${OUT} gl_FragColor=vec4(uC,1.); }` });
      if (!fat) continue; const fan = []; for (let i = 0; i < q.length; i += 2) fan.push(...q[0], ...q[i], ...q[i + 1]); const S = { stencilWrite: true, depthWrite: false };
      // Count the turns of the line round each pixel: + for one direction, - for the other. Not 0 = inside the skin, also where two skins overlap.
      for (const [side, op] of [[THREE.FrontSide, THREE.IncrementWrapStencilOp], [THREE.BackSide, THREE.DecrementWrapStencilOp]]) add(fan, 50, { ...S, side, colorWrite: false, depthTest: false, stencilFunc: THREE.AlwaysStencilFunc, stencilZPass: op, vertexShader: VW(''), fragmentShader: 'void main(){ gl_FragColor=vec4(0.); }' });
      const k = (a, b) => { const r = [0, 0, 0]; r[ax] = q[0][ax]; r[u] = a; r[v] = b; return r }, wide = [...k(-3, -3), ...k(3, -3), ...k(-3, 3), ...k(-3, 3), ...k(3, -3), ...k(3, 3)]; add(wide, 51, { ...S, uniforms: { uBa: uni.uBa, uBb: uni.uBb }, stencilFunc: THREE.NotEqualStencilFunc, stencilRef: 0, vertexShader: VW('gl_Position.z=gl_Position.w*.99999;'), fragmentShader: `precision highp float; ${BOX} void main(){ ${OUT} gl_FragColor=vec4(.80,.66,.38,1.); }` });
      // Seen straight on, nothing shows outside the skin of the cut. It comes back when you turn the view.
      add(wide, 52, { ...S, depthTest: false, stencilFunc: THREE.EqualStencilFunc, stencilRef: 0, blending: THREE.CustomBlending, blendSrc: THREE.ZeroFactor, blendDst: THREE.OneMinusSrcAlphaFactor, uniforms: { uCut: uni.uCut }, vertexShader: VW(''), fragmentShader: 'precision highp float; uniform vec4 uCut; void main(){ float f=dot(uCut.xyz,vec3(viewMatrix[0][2],viewMatrix[1][2],viewMatrix[2][2])); gl_FragColor=vec4(0.,0.,0.,smoothstep(.8,.94,f)); }' }) }
  }
  function cut(n, d, box, deep = 9) { uni.uDeep.value = deep; const on = n ? 1 : 0; if (on != uni.uCutOn.value) for (const l of TUBES) { const m = meshes[l].solid.material; m.side = on ? THREE.DoubleSide : THREE.FrontSide; m.needsUpdate = true } uni.uCutOn.value = on; if (n) uni.uCut.value.set(...n, d); else section(null); uni.uBa.value.set(...(box ? box[0] : [-9, -9, -9])); uni.uBb.value.set(...(box ? box[1] : [9, 9, 9])); dirty = true }
  // The middle of a part where the plane cuts it, inside a box. ax: 0 x, 1 y, 2 z. sheet: a point on a thin layer.
  function slice(i, ax, at, box, sheet) { const p = parts[i], a = data.raw.pos, S = data.meta.size / 65535, lo = data.meta.lo, [v0, t0] = data.at[i], ix = data.raw.idx, q = [], g = (k, c) => a[(v0 + k) * 4 + c] * S + lo[c]; for (let t = t0; t < t0 + p[5] * 3; t += 3) for (let e = 0; e < 3; e++) { const A = ix[t + e], B = ix[t + (e + 1) % 3], x = g(A, ax) - at, y = g(B, ax) - at; if (x < 0 == y < 0) continue; const f = x / (x - y), w = [0, 1, 2].map(c => g(A, c) + (g(B, c) - g(A, c)) * f); if (box && [0, 1, 2].some(c => w[c] < box[0][c] || w[c] > box[1][c])) continue; q.push(w) } if (!q.length) return null; const m = [0, 1, 2].map(c => q.reduce((s, w) => s + w[c], 0) / q.length), d = w => Math.hypot(...w.map((x, c) => x - m[c])); let r = 0; for (const w of q) r = Math.max(r, d(w)); if (sheet) return { p: V3(...q[Math.floor(q.length * .37)]), r }; const near = q.filter(w => d(w) < r * .45); return { p: V3(...(near.length > q.length * .3 && r > .02 && near.length < q.length ? near.reduce((s, w) => d(w) < d(s) ? w : s) : m)), r } }
  // The place of a point after the movement.
  function moved(p, deg) { const c = V3(...joint.c); return V3(...p).sub(c).applyAxisAngle(uni.uAx.value, deg * RAD).add(c) }
  const ease = x => x < .5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
  function aim() { const { t, yaw, pitch, d } = view, c = Math.cos(pitch); cam.position.set(t.x + Math.sin(yaw) * c * d, t.y - Math.cos(yaw) * c * d, t.z + Math.sin(pitch) * d); cam.lookAt(t); cam.near = Math.max(.01, d - 1.3); cam.far = d + 2; if (d < 1.4) cam.near = Math.max(.012, d * .12); cam.setViewOffset(WD, H, shift.x, shift.y, WD, H); cam.updateProjectionMatrix(); cam.updateMatrixWorld(); uni.uPx.value = 2 * Math.tan(cam.fov * Math.PI / 360) / H }
  function loop(ts) {
    requestAnimationFrame(loop); const dt = Math.min(.06, (ts - lastT) / 1000 || .016); if (document.hidden) { lastT = ts; return }
    if (fly) { fly.k = Math.min(1, fly.k + dt / fly.time); const e = ease(fly.k), hop = Math.sin(e * Math.PI) * fly.hop; view.t.lerpVectors(fly.a.t, fly.b.t, e); view.yaw = fly.a.yaw + (fly.b.yaw - fly.a.yaw) * e; view.pitch = fly.a.pitch + (fly.b.pitch - fly.a.pitch) * e; view.d = Math.exp(Math.log(fly.a.d) * (1 - e) + Math.log(fly.b.d) * e) + hop; if (fly.k == 1) fly = null; dirty = true }
    if (Math.abs(spin.x) + Math.abs(spin.y) > .0004 && !held) { view.yaw += spin.x; turn(spin.y); const k = Math.exp(-dt * 5); spin.x *= k; spin.y *= k; dirty = true }
    if (Math.abs(goalShift.x - shift.x) + Math.abs(goalShift.y - shift.y) > .5) { const k = 1 - Math.exp(-dt * 8); shift.x += (goalShift.x - shift.x) * k; shift.y += (goalShift.y - shift.y) * k; dirty = true }
    if (uni.uTurn.value != turnGoal) { const d = turnGoal - uni.uTurn.value, st = Math.min(Math.abs(d), Math.max(.06, Math.min(1.7, Math.abs(d) * 3.2)) * dt); uni.uTurn.value = Math.abs(d) < .002 ? turnGoal : uni.uTurn.value + Math.sign(d) * st; dirty = true }
    blend(dt); if (flowing && !uni.uCalm.value) { if (!dirty && ts - lastT < 30) return; uni.uTime.value += dt; dirty = true }
    if (!dirty) { lastT = ts; return } const gap = ts - lastT; lastT = ts; dirty = false;
    // A slow phone gets fewer pixels. The size changes just before the drawing, so the screen never flashes.
    if (gap < 400) { slow = slow * .93 + gap * .07; if (slow > 45 && ratio > .8 && ++late > 20) { late = 0; slow = 25; ratio = Math.max(.75, ratio * .8); gl.setPixelRatio(ratio); gl.setSize(WD, H, false) } }
    aim(); gl.render(scene, cam); onDraw();
  }
  let late = 0, held = false;
  const turn = dy => { view.pitch = Math.max(-1.35, Math.min(1.35, view.pitch + dy)) };
  const pan = (dx, dy) => { const k = 2 * Math.tan(cam.fov * Math.PI / 360) * view.d / H, r = V3().setFromMatrixColumn(cam.matrixWorld, 0), u = V3().setFromMatrixColumn(cam.matrixWorld, 1); view.t.addScaledVector(r, -dx * k).addScaledVector(u, dy * k); view.t.clamp(V3(-.6, -.4, -.05), V3(.6, .4, 1.8)) };
  const zoom = k => { view.d = Math.max(.12, Math.min(7, view.d * k)); dirty = true };
  let onTap = () => { };
  function input() {
    const P = new Map(); let gone = 0, base = null;
    el.addEventListener('pointerdown', e => { el.setPointerCapture(e.pointerId); P.set(e.pointerId, { x: e.clientX, y: e.clientY }); if (P.size == 1) { gone = 0 } else gone = 99; held = true; fly = null; spin = { x: 0, y: 0 }; base = null });
    el.addEventListener('pointermove', e => { const p = P.get(e.pointerId); if (!p) return; const dx = e.clientX - p.x, dy = e.clientY - p.y; p.x = e.clientX; p.y = e.clientY;
      if (P.size == 1) { gone += Math.abs(dx) + Math.abs(dy); if (gone < 7) return; if (e.buttons & 2 || e.shiftKey) pan(dx, dy); else { spin = { x: -dx * .0075, y: dy * .006 }; view.yaw += spin.x; turn(spin.y) } }
      else { const [a, b] = [...P.values()], m = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, d: Math.hypot(a.x - b.x, a.y - b.y) }; if (base) { zoom(base.d / Math.max(20, m.d)); pan(m.x - base.x, m.y - base.y) } base = m } dirty = true });
    const up = e => { const had = P.delete(e.pointerId); base = null; if (!P.size) { held = false; if (had && gone < 7 && e.type == 'pointerup') { const r = el.getBoundingClientRect(); onTap(pick(e.clientX - r.left, e.clientY - r.top)) } } };
    el.addEventListener('pointerup', up); el.addEventListener('pointercancel', up); el.addEventListener('contextmenu', e => e.preventDefault());
    el.addEventListener('wheel', e => { e.preventDefault(); fly = null; zoom(Math.exp(Math.max(-60, Math.min(60, e.deltaY)) * .0035)) }, { passive: false });
  }
  // Finds the part below a finger. A finger is wide, so the nearest vessel or nerve inside a small square wins.
  let wanted = null;   // the quiz: a tap near the correct part is good, a finger is wider than a vessel
  function pick(x, y) { let near = -1;
    aim(); cam.setViewOffset(WD, H, shift.x + x - 20, shift.y + y - 20, 41, 41); cam.updateProjectionMatrix(); let hit = -1;
    for (const key of ['p1', 'p5']) {
      const keep = []; for (const l of LAYERS) for (const [k, m] of Object.entries(meshes[l])) if (m.isMesh) { keep.push([m, m.visible, m.material]); if (k == 'solid' && key == 'p1' && m.visible) m.material = meshes[l].p1; else if (k == 'pre' && key == 'p5' && m.visible) m.material = meshes[l].p5; else m.visible = false }
      gl.setRenderTarget(pickRT); gl.clear(); gl.render(scene, cam); gl.readRenderTargetPixels(pickRT, 0, 0, 41, 41, pickBuf); gl.setRenderTarget(null); keep.forEach(([m, v, t]) => { m.visible = v; m.material = t });
      let best = 1e9; for (let j = 0; j < 41; j++) for (let i = 0; i < 41; i++) { const o = (j * 41 + i) * 4, id = pickBuf[o] + pickBuf[o + 1] * 256 - 1; if (id < 0 || id >= parts.length) continue; if (wanted && wanted(id) && Math.hypot(i - 20, j - 20) < 14) near = id; const s = Math.hypot(i - 20, j - 20) + (TUBES.includes(parts[id][2]) ? parts[id][2] == 'lymph' ? -4 : 0 : 17) + (now[id * 8] > 128 ? 9 : 0); if (s < best && (TUBES.includes(parts[id][2]) || Math.hypot(i - 20, j - 20) < 4)) { best = s; hit = id } } if (hit >= 0) break
    } dirty = true; return near >= 0 ? near : hit }
  const project = p => { const q = p.clone().project(cam); return { x: (q.x + 1) / 2 * WD, y: (1 - q.y) / 2 * H, z: q.z } };
  // Moves the camera so that a box fills the free part of the screen.
  function look(box, face, opt = {}) {
    const yaw0 = { front: 0, back: Math.PI, left: Math.PI / 2, right: -Math.PI / 2 }[face], c = V3((box[0][0] + box[1][0]) / 2, (box[0][1] + box[1][1]) / 2, (box[0][2] + box[1][2]) / 2), s = [0, 1, 2].map(k => box[1][k] - box[0][k]); let yaw = opt.yaw !== undefined ? opt.yaw : yaw0 === undefined ? view.yaw : yaw0 + (opt.turn || 0); if (yaw0 !== undefined || opt.yaw !== undefined) yaw += Math.round((view.yaw - yaw) / 6.28318) * 6.28318;
    const w = Math.abs(Math.cos(yaw)) * s[0] + Math.abs(Math.sin(yaw)) * s[1], fw = Math.max(120, WD - inset.l - inset.r), fh = Math.max(120, H - inset.t - inset.b), k = 2 * Math.tan(cam.fov * Math.PI / 360) / H, tip = Math.abs(opt.pitch ?? .05), hh = Math.cos(tip) * s[2] + Math.sin(tip) * (Math.abs(Math.cos(yaw)) * s[1] + Math.abs(Math.sin(yaw)) * s[0]), d = Math.max(opt.min || .42, Math.max(hh / fh, w / fw) / k * (opt.pad || 1.12) + Math.max(s[0], s[1]) / 2 * .5);
    const b = { t: c, yaw, pitch: opt.pitch ?? .05, d }; if (opt.now || uni.uCalm.value) { Object.assign(view, b); fly = null; dirty = true; return } const far = view.t.distanceTo(c); fly = { a: { t: view.t.clone(), yaw: view.yaw, pitch: view.pitch, d: view.d }, b, k: 0, time: opt.time || Math.min(1.7, .75 + far * 1.1), hop: Math.min(.5, far * .35) } }
  return { cut, slice, section, outline, get isCut() { return !!uni.uCutOn.value }, pose, turnTo, moved, get turned() { return uni.uTurn.value / RAD }, start, unpack, spot, dots, get cam() { return cam }, set, look, project, zoom, pick, want: f => { wanted = f }, LAYERS, TUBES, COLOR, view, get spots() { return data.spots }, get size() { return { w: WD, h: H, inset, ratio } }, setInset(i) { inset = { ...inset, ...i }; place() }, stage(c) { uni.uStage.value.set(c); dirty = true }, calm(v) { uni.uCalm.value = v ? 1 : 0; dirty = true }, set onDraw(f) { onDraw = f }, set onTap(f) { onTap = f }, get busy() { return !!fly || moving || uni.uTurn.value != turnGoal }, wake() { dirty = true }, spinBy(x, y = 0) { fly = null; spin = { x, y }; dirty = true }, slide(x, y) { fly = null; pan(x, y); dirty = true }, vec: a => V3(...a), get eye() { return cam.position } };
})();
