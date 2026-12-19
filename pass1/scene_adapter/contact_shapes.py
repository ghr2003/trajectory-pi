"""Optional, reference-grounded geometry for lateral support by a named capsule."""
from bisect import bisect_right
from itertools import product

import numpy as np

from .interaction_parts import _rotation

LOADED = {'engage', 'maintain', 'regrasp'}
FIELDS = {'id','kind','module_ids','reference_indices','hand_region','object_part','axis_object_local',
          'outward_side_object_local','max_axis_angle_deg','max_station_gap_m','evidence'}
EXPOSED_PAD = 'outermost_exposed_pad_mesh'


def _duty(declaration,progress):
    from bisect import bisect_right
    rows=declaration['template_schedule'];j=bisect_right([r['progress'] for r in rows],progress)-1
    if j<0 or rows[j]['state'] not in ('engage','maintain','regrasp') or not rows[j].get('load_required',True):return 0.
    anchors=declaration['anchors'];i=bisect_right([a[0] for a in anchors],progress)
    if i==0:return anchors[0][1]
    if i==len(anchors):return anchors[-1][1]
    (a,va),(b,vb)=anchors[i-1:i+1];u=(progress-a)/(b-a)
    return va+(vb-va)*u*u*(3.-2.*u)



def _unit(value):
    a = np.asarray(value)
    if a.shape != (3,) or a.dtype.kind not in 'fiu' or not np.isfinite(a).all() or abs(np.linalg.norm(a)-1)>1e-6:
        raise ValueError('Contact shape needs unit vectors in the object frame')
    return a / np.linalg.norm(a)


def _finite(value):
    return type(value) in (float,int) and np.isfinite(value)


def validate_contact_shapes(document, task):
    """Validate this optional author field without changing historical documents."""
    if 'contact_shapes' not in document:
        return
    shapes = document['contact_shapes']
    if not isinstance(shapes,list) or not shapes:
        raise ValueError('Declare a nonempty array of contact shapes or omit it')
    modules = {m['id']:m for m in document['interaction_scoring']['modules']}
    parts = document['interaction_scoring']['parts']
    n = int(task['frames'])
    seen = set()
    intervals = {}
    for s in shapes:
        if (not isinstance(s,dict) or set(s) not in (FIELDS, FIELDS | {'hand_surface_requirement'}) or s['kind']!='capsule_lateral_support_v1'
                or not all(isinstance(s[k],str) and s[k].strip() for k in ('id','hand_region','object_part','evidence'))
                or s['id'] in seen):
            raise ValueError('Invalid or duplicate authored contact shape')
        if 'hand_surface_requirement' in s and (s['hand_surface_requirement'] != EXPOSED_PAD):
            raise ValueError('Unsupported authored hand surface or anatomical contact region')
        seen.add(s['id'])
        roles, span = s['module_ids'], s['reference_indices']
        if (not isinstance(roles,list) or not roles or not all(type(m) is str and m in modules for m in roles)
                or len(roles)!=len(set(roles)) or not isinstance(span,list) or len(span)!=2
                or not all(type(i) is int for i in span) or not 0<=span[0]<span[1]<n):
            raise ValueError('Contact shape refers to an invalid module or final reference interval')
        if not (_finite(s['max_axis_angle_deg']) and 0<=s['max_axis_angle_deg']<45
                and _finite(s['max_station_gap_m']) and s['max_station_gap_m']>=0):
            raise ValueError('Invalid authored axial alignment or station gap')
        if abs(_unit(s['axis_object_local']) @ _unit(s['outward_side_object_local']))>1e-6:
            raise ValueError('Material support side must be perpendicular to its long axis')
        if parts.get(s['object_part'],{}).get('kind')!='rigid_region':
            raise ValueError('Contact shape requires an explicitly bound rigid material')
        for key in roles:
            hand=parts[modules[key]['control_part']]
            if s['hand_region'] not in hand['contact_regions']:
                raise ValueError('Contact shape references an undeclared hand region')
            for a,b in intervals.get(key,[]):
                if span[0]<b and a<span[1]:
                    raise ValueError('Overlapping contact shape intervals for one module')
            intervals.setdefault(key,[]).append(span)


class MaterialSurface:
    """Signed distance to native convex material; cropping never creates a fake face."""
    def __init__(self, model, part, data):
        self.model, self.part = model, part
        self.crop = part.get('selection_bounds_local_m')
        self.update(data)

    def update(self, data):
        model, part = self.model, self.part
        import mujoco
        from scipy.spatial import ConvexHull
        self.crop=part.get('selection_bounds_local_m')
        self.pieces=[]
        for g in part['geom_ids']:
            root = part['body_id']
            root_rotation = data.xmat[root].reshape(3, 3)
            rot = root_rotation.T @ data.geom_xmat[g].reshape(3, 3)
            pos = (data.geom_xpos[g] - data.xpos[root]) @ root_rotation
            if model.geom_type[g]==mujoco.mjtGeom.mjGEOM_BOX:
                vertices=np.asarray(list(product((-1.,1.),repeat=3)))*model.geom_size[g]
            elif model.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH:
                mesh=model.geom_dataid[g]; first=model.mesh_vertadr[mesh]
                vertices=model.mesh_vert[first:first+model.mesh_vertnum[mesh]]
            else:
                raise ValueError('Capsule side support currently requires mesh or box target collision material')
            vertices=vertices@rot.T+pos; hull=ConvexHull(vertices)
            self.pieces.append((g,vertices[hull.simplices],hull.equations))

    @staticmethod
    def _closest(center, faces, planes):
        normal=planes[:,:3]; dist=normal@center+planes[:,3]
        i=int(np.argmax(dist))
        if dist[i]<=0:
            return dist[i],center-dist[i]*normal[i],normal[i]
        # Per triangle the nearest point is its plane projection (when inside)
        # or a projection onto one of its three closed edges.
        a,b,c=faces.transpose(1,0,2)
        foot=center-dist[:,None]*normal
        u,v=b-a,c-a; w=foot-a
        dot=lambda x,y:np.einsum('ij,ij->i',x,y)
        uu,vv,uv=dot(u,u),dot(v,v),dot(u,v)
        face_normal = np.cross(u,v)
        det = dot(face_normal,face_normal)
        wu,wv=dot(w,u),dot(w,v)
        s = np.divide(vv*wu-uv*wv, det, out=np.full_like(det, np.nan), where=det>0)
        t = np.divide(uu*wv-uv*wu, det, out=np.full_like(det, np.nan), where=det>0)
        candidates=[foot[(s>=0)&(t>=0)&(s+t<=1)]]
        for first,last in ((a,b),(b,c),(c,a)):
            edge=last-first
            ratio=np.clip(dot(center-first,edge)/dot(edge,edge),0,1)
            candidates.append(first+ratio[:,None]*edge)
        points=np.concatenate(candidates); offsets=center-points; distances=dot(offsets,offsets)
        k=int(np.argmin(distances)); length=np.sqrt(distances[k])
        return length,points[k],offsets[k]/length

    def station(self, center, radius):
        witnesses=[]
        for g,faces,planes in self.pieces:
            distance,point,normal=self._closest(center,faces,planes)
            if self.crop is not None and (np.any(point<self.crop[0]) or np.any(point>self.crop[1])):
                continue
            witnesses.append(dict(object_geom_id=g,center_object_local_m=center.tolist(),point_object_local_m=point.tolist(),
                                  outward_normal_object_local=normal.tolist(),gap_m=float(distance-radius),center_inside=bool(distance<0)))
        if not witnesses:
            raise ValueError('No station witness on the selected collision material inside its crop')
        return min(witnesses,key=lambda w:w['gap_m'])

    def inside_crop(self, point):
        return self.crop is None or (np.all(point >= self.crop[0]) and np.all(point <= self.crop[1]))

    def sidewall_witness(self, geometry, rule, centers):
        """Identify the open cylindrical flank against an actual selected convex material."""
        import mujoco
        model, data = geometry.model, geometry.data
        obj, hand = rule['object_body_id'], rule['hand_geom_id']
        rotation, origin = data.xmat[obj].reshape(3, 3), data.xpos[obj]
        axis = centers[1] - centers[0]
        length = np.linalg.norm(axis)
        axis /= length
        radius = rule['capsule_radius_m']
        side = _unit(rule['outward_side_object_local'])
        eps = 256 * np.finfo(float).eps
        gap_limit = rule['max_station_gap_m'] + eps * radius
        # Only numerical error in the identity p_hand = centerline - radius*n.
        radial_error = max(eps * max(1., np.linalg.norm(origin)), np.sqrt(eps) * radius)
        surface = rule.get('hand_surface')
        if surface:
            from .pad_surface import exposed_skin
            hand_body = rule['hand_body_id']
            hand_rot = data.xmat[hand_body].reshape(3, 3)
            object_to_hand = rotation.T @ hand_rot
            ends_body = np.asarray(rule['capsule_endpoints_body_local_m'])
            pieces = {gid:(faces, planes) for gid, faces, planes in self.pieces}

        def witness(g, kind, ph, po, normal, gap):
            u = float((ph - centers[0]) @ axis / length)
            if not (eps < u < 1 - eps and gap <= gap_limit and self.inside_crop(po)):
                return None
            cosine = float(side @ normal)
            if cosine <= eps:
                return None
            radial = ph - (centers[0] + u * length * axis)
            if np.linalg.norm(radial + radius * normal) > radial_error:
                return None
            result = dict(method=kind, object_geom_id=int(g), hand_geom_id=hand,
                        axis_fraction=u, outward_side_cosine=cosine, normal_axis_dot=float(normal @ axis),
                        hand_point_object_local_m=ph.tolist(), material_point_object_local_m=po.tolist(),
                        outward_normal_object_local=normal.tolist(), gap_m=float(gap), force_measured=False)
            if surface:
                ray = radial @ object_to_hand / np.linalg.norm(radial)
                station = ends_body[0] + u*(ends_body[1]-ends_body[0])
                skin = exposed_skin(surface, station, ray, -normal @ object_to_hand)
                if skin is None:
                    return None
                body_point = np.asarray(skin['point_body_local_m'])
                point = (body_point @ hand_rot.T + data.xpos[hand_body] - origin) @ rotation
                skin_gap, target, _ = self._closest(point, *pieces[g])
                if not self.inside_crop(target):
                    return None
                skin.update(point_object_local_m=point.tolist(), skin_material_gap_m=float(skin_gap),
                            material_point_object_local_m=target.tolist(), object_geom_id=int(g))
                result['hand_surface'] = skin
            return result

        eligible = {g for g, _, _ in self.pieces if model.geom_contype[g] & model.geom_conaffinity[hand]
                    or model.geom_contype[hand] & model.geom_conaffinity[g]}
        mujoco.mj_collision(model, data)
        for c in data.contact:
            a, b = map(int, c.geom)
            if hand not in (a, b):
                continue
            g = b if a == hand else a
            if g not in eligible:
                continue
            normal = (1 if b == hand else -1) * c.frame[:3] @ rotation
            mid = (c.pos - origin) @ rotation
            half = .5 * c.dist * normal
            found = witness(g, 'native_manifold', mid + half, mid - half, normal, c.dist)
            if found is not None:
                return found

        for g, faces, planes in self.pieces:
            if g not in eligible:
                continue
            pair = np.zeros(6)
            cutoff = model.geom_rbound[g] + model.geom_rbound[hand] + radius
            gap = mujoco.mj_geomDistance(model, data, hand, g, cutoff, pair)
            if abs(gap) > radial_error and gap < cutoff:
                ph, po = (pair.reshape(2, 3) - origin) @ rotation
                found = witness(g, 'native_closest_pair', ph, po, (ph-po)/gap, gap)
                if found is not None:
                    return found
            # For a convex material the distance along an exterior line is convex.
            # A zero axial derivative at an interior station certifies a closest
            # pair with a radial common normal. This also covers flat parallel faces
            # for which a native collision routine can return only a seam endpoint.
            def query(u):
                center = centers[0] + u * length * axis
                distance, po, normal = self._closest(center, faces, planes)
                slope = float(normal @ axis)
                if distance >= 0 and abs(slope) <= eps:
                    found = witness(g, 'analytic_convex_sidewall', center-radius*normal, po, normal, distance-radius)
                    if found is not None:
                        return slope, found, normal
                return slope, None, normal

            lo, hi = 0., 1.
            # A monotone distance with its sole minimum on an end has no
            # interior common normal. Do not approximate it by creeping inward.
            if query(lo)[0] > eps or query(hi)[0] < -eps:
                continue
            for _ in range(55):
                u = (lo + hi) / 2.
                slope, found, normal = query(u)
                if found is not None:
                    return found
                if abs(slope) <= eps:
                    if surface:
                        # A parallel material face may span exposed skin and hard
                        # shell. The collision routine can choose either endpoint.
                        from .pad_surface import axial_candidates
                        for candidate in axial_candidates(surface, ends_body, -normal @ object_to_hand):
                            _, found, _ = query(candidate)
                            if found is not None:
                                return found
                    break
                if slope < 0:
                    lo = u
                else:
                    hi = u
                if hi-lo <= eps:
                    break
        return None


def _resolve(model, parts, binding, s):
    import mujoco
    from .area_contact_profile import ELASTOMER_DWIDTH_M

    hand=parts[binding['control_part']]
    region=s['hand_region']; original=hand['contact_regions'][region]; part=parts[s['object_part']]
    subset='pad_regions' if 'hand_surface_requirement' in s else 'primary_regions'
    ids=hand.get(subset,{}).get(region,original)
    used_recessed_backing = False
    if len(ids)!=1 and region in hand.get('backing_regions', {}):
        ids=hand['backing_regions'][region]
        used_recessed_backing = True
    if len(ids)!=1:
        raise ValueError('Select one anatomical collision capsule for side support')
    g,=ids; body=int(model.geom_bodyid[g]); gtype=int(model.geom_type[g])
    if gtype==mujoco.mjtGeom.mjGEOM_CAPSULE:
        radius,half=model.geom_size[g,:2]
        skin_radius = float(radius) + (float(ELASTOMER_DWIDTH_M) if used_recessed_backing else 0.0)
        if half<=0 or s['max_station_gap_m']>=skin_radius:
            raise ValueError('Station clearance must be smaller than the selected capsule radius')
        half_axis=_rotation(model.geom_quat[g])[:,2]*half
        ends=np.asarray([model.geom_pos[g]-half_axis,model.geom_pos[g]+half_axis])
    elif gtype==mujoco.mjtGeom.mjGEOM_MESH:
        mesh_id=int(model.geom_dataid[g])
        if mesh_id<0:
            raise ValueError('Select one anatomical collision mesh with valid vertices for side support')
        first=int(model.mesh_vertadr[mesh_id]); num=int(model.mesh_vertnum[mesh_id])
        if num<4:
            raise ValueError('Select one anatomical collision mesh with valid vertices for side support')
        verts=np.asarray(model.mesh_vert[first:first+num],dtype=float)@_rotation(model.geom_quat[g]).T+model.geom_pos[g]
        center=verts.mean(axis=0); centered=verts-center
        eigvals, eigvecs=np.linalg.eigh(centered.T@centered)
        axis_dir=eigvecs[:, int(np.argmax(eigvals))]
        axis_dir/=np.linalg.norm(axis_dir)
        proj=centered@axis_dir; p_lo, p_hi=float(proj.min()), float(proj.max())
        mid=center+0.5*(p_lo+p_hi)*axis_dir
        perp=(verts-mid)-np.outer((verts-mid)@axis_dir, axis_dir)
        skin_radius=float(np.linalg.norm(perp, axis=1).max())
        radius=skin_radius
        half=max(0.5*(p_hi-p_lo)-skin_radius, 0.0)
        if half<=0 or s['max_station_gap_m']>=skin_radius:
            raise ValueError('Station clearance must be smaller than the selected capsule radius')
        half_axis=axis_dir*half
        ends=np.asarray([mid-half_axis, mid+half_axis])
    else:
        raise ValueError('Select one anatomical collision capsule for side support')
    if np.linalg.norm(ends[0])>np.linalg.norm(ends[1]):ends=ends[::-1]
    result = dict(**s,hand_geom_id=g,hand_body_id=body,object_body_id=part['body_id'],
                capsule_endpoints_body_local_m=ends.tolist(),capsule_radius_m=float(skin_radius),
                backing_capsule_radius_m=float(radius))
    if 'hand_surface_requirement' in s:
        if s['hand_surface_requirement'] != EXPOSED_PAD:
            raise ValueError('Unsupported authored hand surface or anatomical contact region')
        from .pad_surface import resolve_pad_surface
        result['hand_surface'] = resolve_pad_surface(model, g, hand['surface_specs'][s['hand_region']])
    return result


def _verify_knot(geometry, material, resolved, index):
    geometry.apply(index);data=geometry.data
    material.update(data)
    hand, obj=resolved['hand_body_id'],resolved['object_body_id']
    ends=np.asarray(resolved['capsule_endpoints_body_local_m'])
    world=ends@data.xmat[hand].reshape(3,3).T+data.xpos[hand]
    centers=(world-data.xpos[obj])@data.xmat[obj].reshape(3,3)
    direction=centers[1]-centers[0];direction/=np.linalg.norm(direction)
    axis=_unit(resolved['axis_object_local']);side=_unit(resolved['outward_side_object_local'])
    alignment = np.clip(abs(direction @ axis), 0, 1)
    angle = float(np.degrees(np.arccos(alignment)))
    tol=64*np.finfo(float).eps
    radius=resolved['capsule_radius_m']
    witnesses=[material.station(c,radius) for c in (centers[0],centers.mean(axis=0),centers[1])]
    for w in witnesses:w['outward_side_cosine']=float(side@w['outward_normal_object_local'])
    if (alignment+tol < np.cos(np.radians(resolved['max_axis_angle_deg']))
            or any(w['center_inside'] or w['gap_m']>resolved['max_station_gap_m']+tol*radius
                   or w['outward_side_cosine']<=tol for w in witnesses)):
        gaps=[round(w['gap_m']*1000,4) for w in witnesses]
        sides=[round(w['outward_side_cosine'],4) for w in witnesses]
        raise ValueError(f"Contact shape {resolved['id']} fails reference knot {index}: angle {angle:.4f} deg, station gaps {gaps} mm, side cosines {sides}")
    sidewall = material.sidewall_witness(geometry, resolved, centers)
    if sidewall is None:
        region = ' with an exposed silicone face' if resolved.get('hand_surface') else ''
        raise ValueError(f"Contact shape {resolved['id']} fails reference knot {index}: no sidewall witness{region} on the selected material and side")
    return dict(reference_index=index,reference_time_s=float(geometry.t[index]),reference_progress=float(geometry.progress[index]),
                axis_angle_deg=angle,stations=witnesses,sidewall=sidewall,reference_only=True)


def _activate_templates(binding, declaration, shape, progress):
    """Add shape-specific templates only for the closed interval and loaded states."""
    first, last = shape['reference_indices']
    left, right = progress[first], progress[last]
    schedule = declaration['template_schedule']
    original = list(schedule)
    times = [row['progress'] for row in original]
    boundaries = [left, right]
    after = None
    if last < len(progress) - 1:
        after = float(np.nextafter(right, np.inf))
        boundaries.append(after)
    for boundary in boundaries:
        i = bisect_right(times, boundary) - 1
        if i < 0 or boundary in times:
            continue
        row = dict(original[i], progress=boundary)
        row.pop('start_after_progress', None)
        if boundary == after:
            # An evaluator with a lower-precision clock takes its own nextafter.
            row['start_after_progress'] = right
        schedule.append(row)
    schedule.sort(key=lambda row: row['progress'])

    templates = binding['contact_templates']
    scales = declaration['template_scales_m']
    for row in schedule:
        if (not left <= row['progress'] <= right or row['state'] not in LOADED
                or not row.get('load_required', True)):
            continue
        i = row['template_index']
        template = templates[i]
        required = all(shape['hand_region'] in group for group in template['alternatives'])
        if template['object_part'] != shape['object_part'] or not required:
            raise ValueError('An active shape must be required by every allowed alternative on its declared material')
        if 'support_shape' in template:
            raise ValueError('Overlapping shape requirements on one template epoch')
        decorated = dict(template, support_shape=shape)
        if decorated not in templates:
            templates.append(decorated)
            scales.append(scales[i])
        row['template_index'] = templates.index(decorated)
    declaration['template_count'] = len(templates)


def bind_contact_shapes(annotation, geometry, base):
    if 'contact_shapes' not in annotation:
        return
    progress = geometry.progress
    validate_contact_shapes(annotation, geometry.bundle)
    parts = base['parts']
    modules = {b['id']: (b, d) for b, d in zip(base['bindings'], base['evaluation']['declarations'])}
    materials = {}
    bound = []
    for shape in annotation['contact_shapes']:
        first, last = shape['reference_indices']
        target = shape['object_part']
        if target not in materials:
            geometry.apply(first)
            materials[target] = MaterialSurface(geometry.model, parts[target], geometry.data)
        object_valid = [geometry.valid(parts[target]['entity'],i) for i in range(len(progress))]
        witnesses = {}
        resolved = None
        for key in shape['module_ids']:
            binding, declaration = modules[key]
            rule = _resolve(geometry.model, parts, binding, shape)
            if resolved is not None and resolved != rule:
                raise ValueError('Linked modules resolve different contact shapes')
            resolved = rule
            _activate_templates(binding, declaration, rule, progress)
            schedule = declaration['template_schedule']
            times = [row['progress'] for row in schedule]
            active = False
            for index in range(first, last + 1):
                p = progress[index]
                if _duty(declaration, p) <= 0:
                    continue
                row = schedule[bisect_right(times, p) - 1]
                valid = row['observable'] and geometry.valid(parts[binding['control_part']]['entity'],index) and object_valid[index]
                if not valid:
                    raise ValueError(f'Missing active contact-shape evidence at reference knot {index}')
                if index not in witnesses:
                    witnesses[index] = _verify_knot(geometry, materials[target], rule, index)
                active = True
            if not active:
                raise ValueError('Contact shape has no loaded reference interval')
        bound.append(dict(definition=resolved, reference_knots=[witnesses[i] for i in sorted(witnesses)]))
    base['contact_shapes'] = bound
    base['contact_shape_review'] = dict(reference_geometry='verified', physical_evidence='pending_first_execution',
                                       ready_for_first_execution=True, physical_acceptance=False)
