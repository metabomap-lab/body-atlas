import bpy,sys,json,numpy as np
src,out=sys.argv[-2:]
bpy.ops.wm.read_factory_settings(use_empty=True)
try: bpy.ops.import_scene.fbx(filepath=src,use_anim=False)
except Exception as e:
    print('legacy fail',e); bpy.ops.wm.fbx_import(filepath=src)
rows=[];geo={}
for i,o in enumerate(bpy.data.objects):
    r=dict(i=i,name=o.name,type=o.type,parent=o.parent.name if o.parent else None)
    if o.type=='MESH':
        m=o.data; m.calc_loop_triangles()
        v=np.empty(len(m.vertices)*3,'f4'); m.vertices.foreach_get('co',v); v=v.reshape(-1,3)
        M=np.array(o.matrix_world); v=v@M[:3,:3].T+M[:3,3]
        t=np.empty(len(m.loop_triangles)*3,'i4'); m.loop_triangles.foreach_get('vertices',t); t=t.reshape(-1,3)
        if np.linalg.det(M[:3,:3])<0: t=t[:,::-1]
        r.update(tris=len(t),mats=[x.name if x else None for x in m.materials])
        if len(v): r.update(lo=v.min(0).round(4).tolist(),hi=v.max(0).round(4).tolist())
        k=np.empty(len(m.loop_triangles),'i4'); m.loop_triangles.foreach_get('material_index',k)
        geo[f'v{i}']=v.astype('f4');geo[f't{i}']=t;geo[f'k{i}']=k.astype('u1')
    rows.append(r)
json.dump(rows,open(out+'.json','w')); np.savez(out+'.npz',**geo)
print(out,len(rows),sum(r.get('tris',0) for r in rows))
