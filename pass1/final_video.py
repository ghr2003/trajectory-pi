"""Synchronized source RGB and three views of the same saved simulator state."""
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from frontend.components import checked, read


@lru_cache(maxsize=1)
def _ffmpeg_supports_ffconcat_vfr():
    """Return True if ffmpeg supports ffconcat per-file options and -fps_mode (FFmpeg >= 5.1)."""
    try:
        out = subprocess.check_output(['ffmpeg', '-version'], stderr=subprocess.DEVNULL, text=True)
    except (OSError, subprocess.SubprocessError):
        return True
    match = re.search(r'ffmpeg\s+version\s+[a-zA-Z]?(\d+)\.(\d+)', out)
    if not match:
        return True
    return (int(match.group(1)), int(match.group(2))) >= (5, 1)


def _setpts_binary_tree(times_us, lo, hi):
    """Build an O(log N)-depth FFmpeg setpts expression mapping frame index N to microsecond PTS."""
    if hi - lo == 1:
        return str(int(times_us[lo]))
    mid = (lo + hi) // 2
    left = _setpts_binary_tree(times_us, lo, mid)
    right = _setpts_binary_tree(times_us, mid, hi)
    return f'if(lt(N\\,{mid})\\,{left}\\,{right})'


def camera_track(bundle, original):
    """Read the camera artifact bound to the same source and exported frame clock."""
    front = read(checked(bundle['sources']['frontend_manifest']))
    if (bundle['sources']['video'] != original or front['source']['video_sha256'] != original['sha256']
            or bundle['source_video_sha256'] != original['sha256']):
        raise ValueError('Camera track belongs to a different source video')
    camera = bundle['artifacts']['camera']
    with np.load(checked(camera), allow_pickle=False) as source:
        frames, pts, times = (source[key] for key in ('source_frame', 'source_pts_s', 'timestamps'))
        poses, K, size = source['T_world_camera'], source['K'], tuple(map(int, source['image_size_wh']))
    if (frames.dtype.kind not in 'iu' or not len(frames) or np.any(frames < 0) or
            any(x.shape != frames.shape or not np.isfinite(x).all() or np.any(np.diff(x) <= 0)
                for x in (frames, pts, times))):
        raise ValueError('Invalid source or reference frame clock')
    intrinsics = bundle['sources']['intrinsics']
    intr = read(checked(intrinsics))
    if (list(size) != front['source']['image_size_wh'] or min(size) <= 0 or
            K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0,0], K[1,1]) <= 0 or
            not np.allclose(K[2], [0,0,1]) or K[1,0] != 0):
        raise ValueError('Invalid source camera intrinsics or image dimensions')
    if np.any(intr.get('distortion_coefficients', [])):
        raise ValueError('Final video requires rectified source RGB or a distortion-aware camera')
    if (poses.shape != (len(frames), 4, 4) or not np.isfinite(poses).all() or
            not np.allclose(poses[:,3,:], [0,0,0,1]) or
            not np.allclose(poses[:,:3,:3].transpose(0,2,1) @ poses[:,:3,:3], np.eye(3), atol=1e-4) or
            not np.allclose(np.linalg.det(poses[:,:3,:3]), 1, atol=1e-4)):
        raise ValueError('Source camera requires a rigid camera-to-world pose per frame')
    return dict(frames=frames, times=times, pts=pts, poses=poses, K=K, size=size,
                source=original, pose_input=camera, intrinsics_input=intrinsics)


def source_projection(K, size, panel):
    """Render with square GL pixels, then warp the virtual pinhole to the input K."""
    w, h = panel
    # The image and its replay get the same integer-sized, centered letterbox.
    scale = min(w/size[0], h/size[1])
    sw, sh = max(1,round(scale*size[0])), max(1,round(scale*size[1]))
    sx, sy = sw/size[0], sh/size[1]
    # Pillow samples in edge coordinates. OpenCV puts pixel centers at integers.
    dest = np.diag([sx,sy,1.]) @ (np.array([[1,0,.5],[0,1,.5],[0,0,1.]]) @ K)
    rays = np.linalg.solve(dest, [[0,sw,sw,0],[0,0,sh,sh],[1,1,1,1]])
    focal = min((w-2)/(2*np.max(np.abs(rays[0]))), (h-2)/(2*np.max(np.abs(rays[1]))))
    virtual = np.array([[focal,0,w/2],[0,focal,h/2],[0,0,1]])
    return (sw, sh), focal, (virtual @ np.linalg.inv(dest))[:2].ravel().tolist()


class FinalVideo:
    width, height, title = 640, 360, 30

    def __init__(self, model, option, track, points, movie, fps, *, presentation_times=None):
        self.model, self.option, self.track = model, option, track
        self.movie, self.fps = Path(movie), fps
        self.presentation_times = None
        if presentation_times is not None:
            times = np.asarray(presentation_times, dtype=float)
            if times.ndim != 1 or not len(times) or times[0] != 0 or not np.isfinite(times).all():
                raise ValueError('VFR presentation needs a finite zero-based frame clock')
            # ffconcat durations are represented in microseconds. Quantize the
            # absolute clock first so rounding never accumulates across frames.
            self.presentation_times = np.rint(times * 1_000_000).astype(np.int64)
            if np.any(np.diff(self.presentation_times) <= 0):
                raise ValueError('VFR frame clock reverses or collapses at encoder resolution')
        self.panel = self.width, self.height
        self.inner, self.focal, self.affine = source_projection(track['K'],track['size'], self.panel)
        self.offset = tuple((x-y)//2 for x,y in zip(self.panel,self.inner))
        # Complete the three-view set with fixed world axes unlike the main source view.
        primary = int(np.argmax(np.mean(abs(track['poses'][:,:3,2]), axis=0)))
        points = np.asarray(points).reshape(-1,3)
        if not len(points) or not np.isfinite(points).all():
            raise ValueError('Finite scene bounds required for fixed orthographic views')
        self.aux = []
        for axis, name, forward, up in [(1,'Front',[0,1,0],[0,0,1]), (0,'Side',[-1,0,0],[0,0,1]),
                                        (2,'Top',[0,0,-1],[0,1,0])]:
            if axis == primary:
                continue
            center = (points.min(0)+points.max(0))/2
            forward, up = np.asarray(forward), np.asarray(up)
            rel = points-center
            half = max(.045, np.max(abs(rel@up)), np.max(abs(rel@np.cross(forward,up))) * self.height/self.width)*1.16
            reach = max(1., float(np.max(abs(rel@forward)))+1.)
            self.aux.append(dict(name=name, pos=(center-forward*reach).tolist(), forward=forward.tolist(),
                                 up=up.tolist(), half_height=float(half), far=2*reach+1))
        self.timeline = []
        self.info = dict(layout='one_row_four_columns', columns=['Original RGB','Source camera (estimated)']+
                         [a['name'] for a in self.aux], auxiliary_views=self.aux,
                         source_camera=dict(K=track['K'].tolist(), image_size_wh=track['size'],
                                            pose_input=track['pose_input'], intrinsics_input=track['intrinsics_input']),
                         panel_size_wh=list(self.panel))
        self.frame = -1

    def __enter__(self):
        import mujoco
        from PIL import ImageFont
        self.stack = ExitStack()
        try:
            self.renderer = self.stack.enter_context(mujoco.Renderer(self.model,height=self.height,width=self.width))
            self.font = ImageFont.load_default()
            sw, sh = self.inner
            self.decoder = subprocess.Popen(['ffmpeg','-nostdin','-v','error','-noautorotate','-threads','1',
                '-i',str(checked(self.track['source'])),'-map','0:v:0','-vf',f'scale={sw}:{sh}',
                '-vsync','0','-threads','1','-pix_fmt','rgb24','-f','rawvideo','pipe:1'],stdout=subprocess.PIPE)
            self.stack.callback(self.close_decoder)
            if self.presentation_times is None:
                self.encoder = self.stack.enter_context(subprocess.Popen(['ffmpeg','-nostdin','-v','error',
                    '-f','rawvideo','-pix_fmt','rgb24','-s',f'{4*self.width}x{self.height+self.title}',
                    '-r',str(self.fps),'-i','pipe:0','-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',
                    '-movflags','+faststart',str(self.movie)],stdin=subprocess.PIPE))
            else:
                self.frame_folder = Path(self.stack.enter_context(tempfile.TemporaryDirectory(dir=self.movie.parent)))
        except BaseException:
            self.stack.close()
            raise
        return self

    def close_decoder(self):
        self.decoder.stdout.close()
        self.decoder.terminate()
        self.decoder.wait()

    def __exit__(self, kind, value, trace):
        try:
            if kind is None and self.presentation_times is not None:
                self.encode_variable_rate()
        finally:
            self.stack.close()
        if kind is None and self.presentation_times is None and self.encoder.returncode:
            raise RuntimeError('Final video encoding failed')

    def encode_variable_rate(self):
        if len(self.timeline) != len(self.presentation_times):
            raise ValueError('VFR rendered frame count differs from its presentation clock')
        if _ffmpeg_supports_ffconcat_vfr():
            manifest = self.frame_folder/'frames.ffconcat'
            with manifest.open('x') as stream:
                stream.write('ffconcat version 1.0\n')
                for index, stamp in enumerate(self.presentation_times):
                    stream.write(f'file frame_{index:08d}.png\noption framerate 1000000\n')
                    if index+1 < len(self.presentation_times):
                        duration = (self.presentation_times[index+1] - stamp)/1_000_000
                        stream.write(f'duration {duration:.6f}\n')
            # The concat description and its relative names are generated above.
            # safe=0 permits its per-file image framerate directive.
            subprocess.run(['ffmpeg','-nostdin','-v','error','-f','concat','-safe','0','-i',str(manifest),
                '-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-fps_mode','vfr',
                '-enc_time_base','1:1000000','-video_track_timescale','1000000',
                '-movflags','+faststart',str(self.movie)], check=True)
            return
        # FFmpeg < 5.1 lacks both `-fps_mode` and ffconcat per-file `option framerate`.
        # Feed numbered PNGs at 1 MHz timebase and assign exact microsecond PTS via balanced-tree setpts.
        script = self.frame_folder/'pts.filter'
        script.write_text('setpts=' + _setpts_binary_tree(self.presentation_times, 0, len(self.presentation_times)))
        subprocess.run(['ffmpeg','-nostdin','-v','error','-framerate','1000000','-start_number','0',
            '-i',str(self.frame_folder/'frame_%08d.png'),'-filter_script:v',str(script),
            '-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-vsync','vfr',
            '-enc_time_base','1:1000000','-video_track_timescale','1000000',
            '-movflags','+faststart',str(self.movie)], check=True)

    def draw(self, data, index, row):
        from PIL import Image, ImageDraw
        track, w, h = self.track, self.width, self.height
        fid = int(track['frames'][index])
        if fid < self.frame:
            raise ValueError('Source frame clock reversed')
        sw, sh = self.inner
        while self.frame < fid:
            pixels = self.decoder.stdout.read(sw*sh*3)
            if len(pixels) != sw*sh*3:
                raise ValueError(f'Original source ended before frame {fid}')
            self.original = Image.frombytes('RGB', self.inner, pixels)
            self.frame += 1
        sheet = Image.new('RGB',(4*w,h+self.title))
        draw = ImageDraw.Draw(sheet)
        for column,label in enumerate(self.info['columns']):
            draw.text((column*w+10,8),label+(f'   f{fid}' if column == 0 else ''),font=self.font,fill='white')
        ox, oy = self.offset
        sheet.paste(self.original,(ox, self.title+oy))
        self.renderer.update_scene(data,scene_option=self.option)
        pose = track['poses'][index]
        for gl in self.renderer.scene.camera:
            gl.pos[:] = pose[:3,3]
            gl.forward[:] = pose[:3,2]
            gl.up[:] = -pose[:3,1]
            gl.orthographic = 0
            gl.frustum_center = 0
            near = gl.frustum_near
            gl.frustum_top = near*h/(2*self.focal)
            gl.frustum_bottom = -gl.frustum_top
        sim = Image.fromarray(self.renderer.render()).transform(self.inner, Image.Transform.AFFINE, self.affine,
                                                               Image.Resampling.BILINEAR)
        sheet.paste(sim,(w+ox,self.title+oy))
        for column, cam in enumerate(self.aux,2):
            for gl in self.renderer.scene.camera:
                gl.pos[:] = cam['pos']
                gl.forward[:] = cam['forward']
                gl.up[:] = cam['up']
                gl.orthographic = 1
                gl.frustum_near, gl.frustum_far = .001, cam['far']
                gl.frustum_top, gl.frustum_bottom = cam['half_height'], -cam['half_height']
                gl.frustum_center = 0
            pixels = self.renderer.render().copy()
            # Preserve dark surfaces against the background even in a level side view.
            self.renderer.enable_segmentation_rendering()
            try:
                background = self.renderer.render()[:,:,0] == -1
            finally:
                self.renderer.disable_segmentation_rendering()
            pixels[background] = [94,99,103]
            sheet.paste(Image.fromarray(pixels),(column*w,self.title))
        output_frame = len(self.timeline)
        if self.presentation_times is None:
            self.encoder.stdin.write(sheet.tobytes())
        else:
            if output_frame >= len(self.presentation_times):
                raise ValueError('VFR rendered more frames than declared')
            sheet.save(self.frame_folder/f'frame_{output_frame:08d}.png')
            row = dict(row, output_pts_s=float(self.presentation_times[output_frame])/1_000_000)
        self.timeline.append(dict(row,output_frame=output_frame, source_frame=fid,
                                  source_pts_s=float(track['pts'][index])))
