import numpy as np
from scipy.spatial.transform import Rotation
from itertools import permutations, product


def transform(T, points):
    return np.asarray(points) @ T[:3,:3].T + T[:3,3]


def pose(v):
    T=np.eye(4);T[:3,:3]=Rotation.from_rotvec(v[:3]).as_matrix();T[:3,3]=v[3:]
    return T


def pose_vector(T):
    return np.r_[Rotation.from_matrix(T[:3,:3]).as_rotvec(),T[:3,3]]


def project(points,K):
    p=np.asarray(points);uv=p@K.T
    return uv[:,:2]/np.maximum(uv[:,2:3],1e-5)


def normalize_camera_gauge(T):
    """One constant SE(3) transform; never re-gauge each frame independently."""
    return np.linalg.inv(T[0])[None]@T


def relative_pose(T_world_object,T_world_hand):
    return np.linalg.inv(T_world_object)@T_world_hand


def read_obj(path):
    vertices=[];faces=[]
    for line in open(path):
        if line.startswith('v '):vertices.append([float(v) for v in line.split()[1:4]])
        elif line.startswith('f '):
            ids=[int(v.split('/')[0]) for v in line.split()[1:]]
            ids=[v-1 if v>0 else len(vertices)+v for v in ids]
            faces.extend([[ids[0],ids[j],ids[j+1]] for j in range(1,len(ids)-1)])
    v=np.asarray(vertices,float);f=np.asarray(faces,int)
    if v.ndim!=2 or v.shape[1]!=3 or not len(f) or not np.isfinite(v).all():raise ValueError('invalid mesh')
    return v,f


def surface_samples(vertices,faces,count=384):
    rng=np.random.default_rng(419)
    tri=vertices[faces];area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
    tri=tri[rng.choice(len(tri),count,p=area/area.sum())]
    uv=rng.random((count,2));uv[uv.sum(1)>1]=1-uv[uv.sum(1)>1]
    return tri[:,0]+uv[:,0:1]*(tri[:,1]-tri[:,0])+uv[:,1:2]*(tri[:,2]-tri[:,0])


def inertia_rotations(vertices, faces):
    """Enumerate the 24 proper signed permutations of area-weighted principal axes."""
    triangles = vertices[faces]
    area = np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0]),axis=1)
    if not np.isfinite(area).all() or not area.sum()>0:
        raise ValueError('Mesh has no finite surface area')
    weights = area/area.sum()
    center = weights@triangles.mean(1)
    triangles = triangles-center
    sums = triangles.sum(1)
    moment = (np.einsum('t,tvi,tvj->ij',weights,triangles,triangles) +
              np.einsum('t,ti,tj->ij',weights,sums,sums))/12
    _, axes = np.linalg.eigh(moment)
    axes = axes[:,::-1].copy()
    for i in range(3):
        axes[:,i] *= np.sign(axes[np.abs(axes[:,i]).argmax(),i])
    result = [np.eye(3)]
    for axes_order in permutations(range(3)):
        for signs in product((-1,1),repeat=3):
            local = np.eye(3)[:,axes_order]*signs
            if np.linalg.det(local)>0 and not np.array_equal(local,np.eye(3)):
                result.append(axes@local@axes.T)
    return np.stack(result)


def sample_colored_obj(path, count, bind_resource=None):
    """Draw stable barycentric samples and retain measured asset color support."""
    from .appearance import load_obj, texture_uv_options

    mesh = load_obj(path,bind_resource=bind_resource)
    vertices = mesh['vertices']
    faces = np.asarray([[corner[0] for corner in face['corners']] for face in mesh['faces']],dtype=np.int64)
    if (vertices.ndim!=2 or vertices.shape[1]!=3 or not len(faces) or
            not np.isfinite(vertices).all() or faces.min()<0 or faces.max()>=len(vertices)):
        raise ValueError('Invalid colored OBJ geometry')
    triangles = vertices[faces]
    normal = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    area = np.linalg.norm(normal,axis=1)
    if not np.isfinite(area).all() or not area.sum()>0:
        raise ValueError('Mesh has no finite surface area')
    edges = np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1)
    _, incidence = np.unique(edges,axis=0,return_counts=True)
    if np.all(incidence==2):
        centered = triangles-vertices.mean(0)
        if np.einsum('ti,ti->',centered[:,0],normal)<0:
            normal = -normal
    else:
        # Keep open-surface winding unless independently provided normals
        # resolve a face's orientation.
        refs = np.asarray([mesh['normals'][corner[2]] if corner[2] is not None else [0,0,0]
                           for face in mesh['faces'] for corner in face['corners']]).reshape(-1,3,3)
        normal[np.einsum('ti,ti->t',normal,refs.sum(1))<0] *= -1
    rng = np.random.default_rng(419)
    picked = rng.choice(len(faces),count,p=area/area.sum())
    uv = rng.random((count,2))
    reflect = uv.sum(1)>1
    uv[reflect] = 1-uv[reflect]
    barycentric = np.column_stack((1-uv.sum(1),uv))
    points = np.einsum('si,sij->sj',barycentric,triangles[picked])
    normals = normal[picked]/area[picked,None]

    rgb = np.asarray([color if color is not None else [np.nan]*3 for color in mesh['colors']],float)
    valid_rgb = np.isfinite(rgb).all(-1)
    if valid_rgb.any() and rgb[valid_rgb].max()>1:
        rgb = rgb/255
    valid_rgb &= ((rgb>=0)&(rgb<=1)).all(-1)
    valid = valid_rgb[faces[picked]].all(-1)
    colors = np.zeros((count,3))
    colors[valid] = np.einsum('si,sij->sj',barycentric[valid],rgb[faces[picked[valid]]])
    sampled_faces = [mesh['faces'][i] for i in picked]
    for material,spec in mesh['materials'].items():
        if not spec.get('texture'):
            continue
        indices = [i for i,face in enumerate(sampled_faces)
                   if face['material']==material and all(corner[1] is not None for corner in face['corners'])]
        if not indices:
            continue
        from PIL import Image
        texture = spec['texture']
        if bind_resource is not None:
            texture = bind_resource(texture)
        with Image.open(texture) as image:
            pixels = np.asarray(image.convert('RGB'),dtype=float)/255
        corners = np.asarray([[mesh['uv'][corner[1]] for corner in sampled_faces[i]['corners']] for i in indices])
        texcoord = np.einsum('si,sij->sj',barycentric[indices],corners)
        scale, offset = texture_uv_options(spec.get('texture_options',[]))
        rows,cols = pixels.shape[:2]
        xy = (texcoord*scale+offset)%1
        xy[:,1] = 1-xy[:,1]
        xy *= [cols-1,rows-1]
        lo = xy.astype(int)
        hi = np.minimum(lo+1,[cols-1,rows-1])
        wx,wy = (xy-lo).T
        colors[indices] = ((1-wy)[:,None]*((1-wx)[:,None]*pixels[lo[:,1],lo[:,0]]+wx[:,None]*pixels[lo[:,1],hi[:,0]])+
                           wy[:,None]*((1-wx)[:,None]*pixels[hi[:,1],lo[:,0]]+wx[:,None]*pixels[hi[:,1],hi[:,0]]))
        valid[indices] = True
    return vertices, faces, points, normals, colors, valid


def fit_plane(points,threshold,seed=12):
    p=np.asarray(points);p=p[np.isfinite(p).all(1)]
    if len(p)<12:raise ValueError('insufficient RGB plane points')
    rng=np.random.default_rng(seed);best=np.zeros(len(p),bool)
    for _ in range(120):
        a,b,c=p[rng.choice(len(p),3,replace=False)];n=np.cross(b-a,c-a)
        if np.linalg.norm(n)<1e-9:continue
        n/=np.linalg.norm(n);keep=np.abs((p-a)@n)<threshold
        if keep.sum()>best.sum():best=keep
    if best.sum()<12:raise ValueError('plane consensus absent')
    c=p[best].mean(0);_,_,vh=np.linalg.svd(p[best]-c,full_matrices=False);n=vh[-1]
    if np.dot(n,-c)<0:n=-n # normal points toward the first camera / free space
    return n,-float(n@c),dict(samples=len(p),inliers=int(best.sum()),rmse=float(np.sqrt(np.mean(((p[best]-c)@n)**2))))


def plane_to_world(n,d):
    """Table becomes z=0; +z remains its observed free-space side."""
    z=np.asarray(n);x=np.array([1.,0.,0.]);x-=z*np.dot(x,z)
    if np.linalg.norm(x)<1e-6:x=np.array([0.,0.,1.]);x-=z*np.dot(x,z)
    x/=np.linalg.norm(x);y=np.cross(z,x);T=np.eye(4);T[:3,:3]=np.stack([x,y,z]);T[2,3]=d
    return T


FINGER_GROUPS={'thumb':(2,3,4),'index':(7,8,9),'middle':(12,13,14),
               'ring':(17,18,19),'little':(22,23,24),'palm':(0,5,10,15,20)}


def finger_sample_pairs(region):
    indices=FINGER_GROUPS[region]
    return [(i,i) for i in indices]+list(zip(indices[:-1],indices[1:]))


def finger_samples(joints,region):
    # SOMA-25 centerline proxies. Distances are NOT skin-surface ground truth.
    return np.asarray(joints)[np.asarray(finger_sample_pairs(region))].mean(1)
