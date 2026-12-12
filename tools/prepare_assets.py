"""Build the public gallery only from the approved diffusion outputs, preserving frame pairs."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess

SITE = Path(__file__).resolve().parents[1]
CUTS = [('junction', 119, 150), ('approach', 4, 28)]
STAGES = [('keep', 'recam'), ('remove', 'delete_recam')]
PIN = 'bc468091856565f8d41b0a19359b0ed64c35baa1bc6f822257c5e8817188071e'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', type=Path, required=True)
    args = parser.parse_args()
    root = args.workspace.resolve() / 'deliverables/research/S1_front3_recam199_20261211'
    manifest = root / 'manifest.json'
    if sha(manifest) != PIN:
        raise ValueError('Unexpected video manifest')
    rows = json.loads(manifest.read_bytes())['rows']
    data = {(r['stage'], r['raw']): r for r in rows if r['camera'] == 'front'}
    output = SITE / 'assets/gallery'
    output.mkdir(parents=True, exist_ok=True)
    assets = []
    for key, start, end in CUTS:
        inputs, posters, origins = [], {}, {}
        count = end - start + 1
        for label, stage in STAGES:
            sources = [data[stage, i] for i in range(start, end + 1)]
            origin = Path(sources[0]['file']).parent
            assert origin.parts[:3] == ('media', stage, 'front')
            for i, row in enumerate(sources, start):
                p = origin / f'raw{i:03d}.webp'
                assert row['file'] == p.as_posix() and sha(root / p) == row['sha256']
                assert (row['width'], row['height']) == (832, 480)
            poster = output / f'{key}-{label}.webp'
            shutil.copyfile(root / sources[0]['file'], poster)
            posters[label] = sha(poster)
            origins[label] = origin.as_posix()
            inputs += ['-framerate', '10', '-start_number', str(start),
                       '-i', str(root / origin / 'raw%03d.webp')]
        video = output / f'{key}.mp4'
        subprocess.run(['ffmpeg', '-v', 'error', '-y', *inputs,
                        '-filter_complex', '[0:v][1:v]hstack=inputs=2',
                        '-frames:v', str(count), '-an', '-c:v', 'libx264', '-crf', '15',
                        '-preset', 'slow', '-g', '10', '-pix_fmt', 'yuv420p',
                        '-movflags', '+faststart', str(video)], check=True)
        info = json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams',
                                                   '-count_frames','-of','json',str(video)]))['streams'][0]
        assert (info['width'], info['height'], info['r_frame_rate'], int(info['nb_read_frames'])) == (1664,480,'10/1',count)
        assets.append(dict(id=key, frame_range_inclusive=[start,end], frame_count=count, fps=10,
                           stages=origins, sha256=sha(video), poster_sha256=posters))
    page = SITE / 'results.json'
    prior = json.loads(page.read_bytes())
    video = prior['video_study']
    result = dict(updated='2026-12-12', selection='scene-065 · 精选正前视扩散输出与独立配对制动实验',
                  video_study=dict(scene=video['scene'],training_step=video['training_step'],
                                   camera_motion='original pose', source=video['source'],
                                   keep='ReCamDriving', remove='Qwen layered edit + ReCamDriving',
                                   manifest_sha256=PIN, clips=assets),
                  feedback_study=prior['feedback_study'],
                  streetworld_bullet_crosscheck=prior['streetworld_bullet_crosscheck'])
    page.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    (SITE/'data.js').write_text('window.STUDY = '+json.dumps(result,ensure_ascii=False,indent=2)+';\n',encoding='utf8')


if __name__ == '__main__':
    main()
