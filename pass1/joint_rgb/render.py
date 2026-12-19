"""RGB projections of fitted geometry, not a simulator replay or 3D proof."""
import argparse,json,subprocess,colorsys
from pathlib import Path
import cv2,numpy as np
from .prepare import load_npz,sha
from .geometry import transform,project


def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--run',required=True);p.add_argument('--video',required=True);p.add_argument('--output',required=True);args=p.parse_args()
    prepared=Path(args.input);run=Path(args.run);out=Path(args.output)
    if out.exists():raise ValueError('fresh video output required')
    m=json.loads((prepared/'INPUT.json').read_text())
    if sha(args.video)!=m['source']['video_sha256']:raise ValueError('video mismatch')
    a=load_npz(prepared/'INPUT.npz');r=load_npz(run/'JOINT_SCENE.npz');lookup={int(v):i for i,v in enumerate(r['source_frame_id'])}
    hands=r.get('hands_joints_world',r['hand_joints_world'][None])
    valid=r.get('hands_valid',r['hand_valid'][None])
    sides=r.get('hand_sides',np.array([m['hand_side']])).tolist()
    W,H=a['image_size_wh'];width=960;height=int(H*width/W);cap=cv2.VideoCapture(args.video)
    fps=float(m['source']['fps']);out.parent.mkdir(parents=True,exist_ok=True)
    process=subprocess.Popen(['ffmpeg','-nostdin','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{width}x{height}',
        '-r',str(fps),'-i','-','-an','-c:v','libx264','-threads','1','-pix_fmt','yuv420p',str(out)],stdin=subprocess.PIPE)
    frame=0
    try:
        while True:
            ok,image=cap.read()
            if not ok:break
            if frame in lookup:
                i=lookup[frame];Ci=np.linalg.inv(r['T_world_camera'][i])
                for k in range(len(m['objects'])):
                    color=tuple(round(255*x) for x in reversed(colorsys.hsv_to_rgb((k*.618033988749895)%1,.75,1.)))
                    if not r['object_pose_finite'][k,i]:continue
                    world=transform(r['T_world_object'][k,i],a[f'mesh_{k}']*r['object_scale'][k]);pc=transform(Ci,world)
                    uv=project(pc,a['K'])
                    for u,v in uv[pc[:,2]>0]:
                        if 0<=u<W and 0<=v<H:cv2.circle(image,(round(u),round(v)),2,color,-1)
                for h,side in enumerate(sides):
                    if not valid[h,i]:continue
                    uv=project(transform(Ci,hands[h,i]),a['K'])
                    color=(40,230,40) if side=='right' else (220,60,220)
                    for u,v in uv:
                        if 0<=u<W and 0<=v<H:cv2.circle(image,(round(u),round(v)),4,color,-1)
            cv2.putText(image,f'frame {frame} | RGB joint fit / unverified scale',(25,45),cv2.FONT_HERSHEY_SIMPLEX,1.,(255,255,255),2)
            process.stdin.write(cv2.resize(image,(width,height)).tobytes());frame+=1
    finally:
        cap.release();process.stdin.close()
        if process.wait(timeout=30):raise RuntimeError('ffmpeg failed')
    out.with_suffix('.json').write_text(json.dumps(dict(frames=frame,source_video_sha256=sha(args.video),joint_arrays_sha256=sha(run/'JOINT_SCENE.npz'),physics_steps=0,interpretation='projection review only'),indent=2)+'\n')


if __name__=='__main__':main()
