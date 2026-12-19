"""OBJ appearance transport and MuJoCo visual assets, separate from collision meshes."""
import hashlib
import io
import math
import os
from pathlib import Path
import shlex
import shutil
import tempfile
from xml.etree import ElementTree as ET
import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def copy_resource(source, folder):
    source=Path(source); folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    digest=sha(source)
    dest=folder/(digest+source.suffix.lower())
    if not dest.exists():shutil.copyfile(source,dest)
    if sha(dest)!=digest:raise ValueError('Appearance resource changed while copying: '+str(source))
    return dest


def export_mujoco_texture(source, folder):
    """Export a visual texture into ``folder`` as a PNG readable by MuJoCo's ``<texture>`` loader.

    PNG files are copied byte-identically via ``copy_resource``; non-PNG image formats
    (e.g. ``.jpg``/``.jpeg``/``.bmp``/``.webp``) are transcoded to deterministic 8-bit RGB/RGBA PNG
    because MuJoCo treats non-PNG ``file=`` extensions as raw custom binary grids.
    """
    source=Path(source); folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    with source.open('rb') as fh:
        is_png=fh.read(8)==b'\x89PNG\r\n\x1a\n'
    if source.suffix.lower()=='.png' and is_png:
        return copy_resource(source,folder)
    from PIL import Image
    with Image.open(source) as im:
        has_alpha=(im.mode in ('RGBA','LA','PA') or ('transparency' in im.info))
        converted=im.convert('RGBA' if has_alpha else 'RGB')
        buf=io.BytesIO()
        converted.save(buf,format='PNG')
    png_bytes=buf.getvalue()
    digest=hashlib.sha256(png_bytes).hexdigest()
    dest=folder/(digest+'.png')
    if not dest.exists():
        fd,tmp_name=tempfile.mkstemp(prefix='.tex_',suffix='.png',dir=str(folder))
        try:
            with os.fdopen(fd,'wb') as fh:
                fh.write(png_bytes)
            os.replace(tmp_name,dest)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
    if sha(dest)!=digest:raise ValueError('Appearance texture changed while exporting: '+str(source))
    return dest


def appearance_dependencies(mesh_path):
    """Resolve declared relative OBJ/MTL files without escaping the mesh folder."""
    mesh=Path(mesh_path).resolve(strict=True)
    root=mesh.parent
    dependencies={}

    def add(parent,name):
        if Path(name).is_absolute():
            raise ValueError('Mesh appearance requires relative resource paths: '+name)
        relative=Path(os.path.normpath(str(parent/name)))
        resolved=(root/relative).resolve(strict=True)
        if not relative.parts or relative.parts[0]=='..' or not resolved.is_relative_to(root) or not resolved.is_file():
            raise ValueError('Mesh appearance may not leave the source mesh folder: '+name)
        dependencies[relative.as_posix()]=resolved
        return relative,resolved

    for line in mesh.read_text().splitlines():
        # Meshes can contain hundreds of thousands of geometric vertices.
        if not line.lstrip().startswith('mtllib'):
            continue
        fields=shlex.split(line,comments=True)
        if fields[0]!='mtllib':
            continue
        for name in fields[1:]:
            relative,material=add(Path(),name)
            for row in material.read_text().splitlines():
                fields=shlex.split(row,comments=True)
                if fields and (fields[0].lower().startswith('map_') or fields[0].lower() in ('bump','disp','decal','norm')):
                    add(relative.parent,fields[-1])
    return dependencies


def transform_obj(source, destination, scale, center=(0,0,0), *, workspace=None):
    """Relocate appearance dependencies, with optional geometry transformation."""
    source=Path(source); destination=Path(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    if scale is not None:
        matrix = np.asarray(scale, float)
        if matrix.shape != (3, 3):
            diagonal = np.broadcast_to(matrix, (3,))
            if np.any(diagonal <= 0):
                raise ValueError('Positive finite mesh scale required')
            matrix = np.diag(diagonal)
        center = np.asarray(center, float)
        if not np.isfinite(matrix).all() or np.linalg.det(matrix) <= 0:
            raise ValueError('A finite, orientation-preserving mesh transform is required')
        normal_matrix = np.linalg.inv(matrix).T

    def resource(path):
        if workspace is not None and not path.resolve().is_relative_to(workspace):
            raise ValueError('Mesh appearance must belong to the Agent workspace: '+str(path))
        return path

    original=source.read_bytes()
    rows=[]; attachments=[]
    for line in original.decode().splitlines():
        values=line.split()
        if not values:rows.append(line); continue
        if scale is not None and values[0] in ('v','vn'):
            xyz=np.asarray(list(map(float,values[1:4])))
            xyz=matrix @ (xyz-center) if values[0]=='v' else normal_matrix @ xyz
            if values[0]=='vn':xyz=xyz/np.linalg.norm(xyz)
            if not np.isfinite(xyz).all():raise ValueError('Invalid mesh coordinate/normal')
            line=' '.join([values[0],*[format(float(v),'.17g') for v in xyz],*values[4:]])
        elif values[0]=='mtllib':
            names=[]
            for name in shlex.split(line,comments=True)[1:]:
                mtl=resource(source.parent/name); material=[]
                for row in mtl.read_text().splitlines():
                    fields=shlex.split(row,comments=True)
                    if fields and (fields[0].lower().startswith('map_') or fields[0].lower() in ('bump','disp','decal','norm')):
                        texture=copy_resource(resource(mtl.parent/fields[-1]),destination.parent)
                        attachments.append(texture)
                        row=' '.join([*fields[:-1],texture.name])
                    material.append(row)
                data=('\n'.join(material)+'\n').encode()
                target=destination.parent/(hashlib.sha256(data).hexdigest()+'.mtl')
                if not target.exists():target.write_bytes(data)
                names.append(target.name); attachments.append(target)
            line='mtllib '+' '.join(names)
        rows.append(line)
    destination.write_bytes(original if scale is None and not attachments else ('\n'.join(rows)+'\n').encode())
    return [dict(path=str(p.resolve()),sha256=sha(p)) for p in sorted(set(attachments))]


def load_obj(path, *, bind_resource=None):
    """Read appearance plus triangulated geometry using OBJ's independent indices."""
    path=Path(path); vertices=[]; colors=[]; uv=[]; normals=[]; faces=[]; materials={}; material=None; group='default'
    def index(raw,size):return int(raw)-1 if int(raw)>0 else size+int(raw)
    for line in path.read_text().splitlines():
        numbers = line.lstrip().startswith(('v ', 'vt ', 'vn ', 'f '))
        if numbers and not any(mark in line for mark in ('\\', '"', "'")):
            row = line.partition('#')[0].split()
        else:
            row = shlex.split(line, comments=True)
        if not row:continue
        tag=row[0]
        if tag=='v':
            vertices.append(list(map(float,row[1:4])))
            colors.append(list(map(float,row[4:7])) if len(row)>=7 else None)
        elif tag=='vt':uv.append(list(map(float,row[1:3])))
        elif tag=='vn':normals.append(list(map(float,row[1:4])))
        elif tag=='usemtl':material=row[1]
        elif tag in ('g','o'):group=' '.join(row[1:])
        elif tag=='mtllib':
            for name in row[1:]:
                current=None; mtl=path.parent/name
                if bind_resource is not None:
                    mtl=bind_resource(mtl)
                for line in mtl.read_text().splitlines():
                    tokens=shlex.split(line,comments=True)
                    if not tokens:continue
                    if tokens[0]=='newmtl':current=materials.setdefault(tokens[1],{'rgba':[1,1,1,1]})
                    elif current is not None:
                        if tokens[0]=='Kd':current['rgba'][:3]=list(map(float,tokens[1:4]))
                        elif tokens[0] in ('d','Tr'):current['rgba'][3]=float(tokens[1]) if tokens[0]=='d' else 1-float(tokens[1])
                        elif tokens[0]=='map_Kd':
                            current['texture']=str((mtl.parent/tokens[-1]).resolve())
                            if len(tokens)>2:current['texture_options']=tokens[1:-1]
        elif tag=='f':
            corners=[]
            for item in row[1:]:
                ix=item.split('/')
                corners.append((index(ix[0],len(vertices)),index(ix[1],len(uv)) if len(ix)>1 and ix[1] else None,
                                index(ix[2],len(normals)) if len(ix)>2 and ix[2] else None))
            faces.extend(dict(corners=[corners[0],corners[i],corners[i+1]],material=material,group=group)
                         for i in range(1,len(corners)-1))
    return dict(vertices=np.asarray(vertices,float),colors=colors,uv=uv,normals=normals,faces=faces,materials=materials)


def texture_uv_options(options):
    """Apply common MTL UV scale/offset at the asset boundary."""
    scale=np.ones(2);offset=np.zeros(2);i=0
    while i<len(options):
        kind=options[i];i+=1
        if kind not in ('-s','-o'):
            raise ValueError('Unsupported MTL texture option: '+kind)
        values=[]
        while i<len(options) and len(values)<3:
            try:values.append(float(options[i]))
            except ValueError:break
            i+=1
        if not values:raise ValueError('MTL UV option needs numeric values')
        target=scale if kind=='-s' else offset
        target[:min(len(values),2)]=values[:2]
    return scale,offset


def write_visual_part(mesh, faces, path, *, vertex_colors=False, uv_transform=None):
    """Write one MuJoCo shape; bake vertex color into a small triangle atlas."""
    vertices=mesh['vertices']; rows=[]; texture=None;normal_count=0
    side=math.ceil(math.sqrt(len(faces))); tile=16
    if vertex_colors:atlas=np.zeros((side*tile,side*tile,3),dtype=np.uint8)
    for i,face in enumerate(faces):
        for vi,_,_ in face['corners']:rows.append('v '+' '.join(map(str,vertices[vi])))
        coords=[]
        if vertex_colors:
            cs=np.asarray([mesh['colors'][vi] or [1,1,1] for vi,_,_ in face['corners']])
            yy,xx=np.mgrid[0:tile,0:tile]; u=xx/(tile-1); v=yy/(tile-1)
            weights=np.stack([np.maximum(1-u-v,0),u,v],axis=-1); weights/=weights.sum(-1,keepdims=True)
            patch=np.clip((weights@cs)*255,0,255).astype(np.uint8)
            y,x=divmod(i,side); atlas[y*tile:(y+1)*tile,x*tile:(x+1)*tile]=patch
            coords=[((x*tile+.5)/(side*tile),1-(y*tile+.5)/(side*tile)),
                    ((x*tile+tile-.5)/(side*tile),1-(y*tile+.5)/(side*tile)),
                    ((x*tile+.5)/(side*tile),1-(y*tile+tile-.5)/(side*tile))]
        elif all(t is not None for _,t,_ in face['corners']):coords=[mesh['uv'][t] for _,t,_ in face['corners']]
        if coords and uv_transform is not None and not vertex_colors:
            coords=np.asarray(coords)*uv_transform[0]+uv_transform[1]
        if len(coords):
            for p in coords:rows.append('vt '+' '.join(map(str,p)))
        normal_ids=[]
        if all(n is not None for _,_,n in face['corners']):
            for _,_,n in face['corners']:
                rows.append('vn '+' '.join(map(str,mesh['normals'][n])))
                normal_count+=1;normal_ids.append(normal_count)
        ids=[3*i+j+1 for j in range(3)]
        # Every partition either has complete UVs or none (chosen by caller).
        rows.append('f '+' '.join(str(j)+(f'/{j}' if len(coords) else ('/' if normal_ids else ''))+
                                 (f'/{normal_ids[k]}' if normal_ids else '') for k,j in enumerate(ids)))
    path.write_text('\n'.join(rows)+'\n')
    if vertex_colors:
        from PIL import Image
        texture=path.with_suffix('.png'); Image.fromarray(atlas).save(texture)
    return texture


def add_visual(tree, body, path, folder, name, rgba=None):
    mesh=load_obj(path); asset=tree.find('asset')
    if asset is None:asset=ET.SubElement(tree,'asset')
    partitions={}
    for face in mesh['faces']:
        uv=all(t is not None for _,t,_ in face['corners'])
        colored=any(mesh['colors'][vi] is not None for vi,_,_ in face['corners'])
        key=(face['material'],uv,colored)
        partitions.setdefault(key,[]).append(face)
    names=[]
    for key,all_faces in partitions.items():
        material,has_uv,colored=key; spec=mesh['materials'].get(material,{})
        uv_transform=texture_uv_options(spec.get('texture_options',[]))
        use_colors=colored and rgba is None and not (has_uv and spec.get('texture'))
        for first in range(0,len(all_faces),16384):
            part=name if not names else name+'_'+str(len(names)); obj=Path(folder)/(part+'.obj')
            texture=write_visual_part(mesh,all_faces[first:first+16384],obj,vertex_colors=use_colors,uv_transform=uv_transform)
            attrs={}
            if rgba is None and texture is None and has_uv and spec.get('texture'):
                texture=export_mujoco_texture(spec['texture'],folder)
            if texture is not None:
                ET.SubElement(asset,'texture',name=part+'_tex',type='2d',file='assets/'+texture.name)
                ET.SubElement(asset,'material',name=part+'_mat',texture=part+'_tex',rgba=' '.join(map(str,spec.get('rgba',[1,1,1,1]))))
                attrs['material']=part+'_mat'
            else:attrs['rgba']=' '.join(map(str,rgba if rgba is not None else spec.get('rgba',[.65,.65,.65,1])))
            ET.SubElement(asset,'mesh',name=part,file='assets/'+obj.name)
            ET.SubElement(body,'geom',name=part,type='mesh',mesh=part,contype='0',conaffinity='0',density='0',**attrs)
            names.append(part)
    return names
