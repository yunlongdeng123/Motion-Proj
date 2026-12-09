"""Independent FFmpeg decoding of all160 published frames into selected review sheets."""
from pathlib import Path
import hashlib,json,subprocess
from PIL import Image,ImageDraw,ImageFont
MEDIA=Path('/root/autodl-tmp/_wsjob/NovelView_video_priors_20261209/reports/gpu_review')
import imageio_ffmpeg
FFMPEG=Path(imageio_ffmpeg.get_ffmpeg_exe())
def main():
 data=json.loads((MEDIA/'review_index.json').read_text(encoding='utf-8'));out=MEDIA/'temporal_verified';out.mkdir(exist_ok=True)
 font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',17);rows=[]
 for case in data['cases']:
  boxes=[x['annotation_projection']['canvas_bbox'] for x in case['keyframes']]
  x0=max(0,int(min(x[0] for x in boxes))-60);x1=min(832,int(max(x[2] for x in boxes))+60)
  y0=max(36,int(min(x[1] for x in boxes))+30-45);width=x1-x0;tw=640;th=round((504-y0)*tw/(2*width))+24
  sheet=Image.new('RGB',(tw*4,th*10),'#0a111c');road=Image.new('RGB',(1664,252*4),'#0a111c')
  cmd=[str(FFMPEG),'-v','error','-i',str(MEDIA/case['video']),'-f','rawvideo','-pix_fmt','rgb24','-vsync','0','-threads','1','pipe:1']
  p=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE);hashes=[];headers=[]
  for i in range(40):
   raw=p.stdout.read(1664*504*3);assert len(raw)==1664*504*3
   im=Image.frombytes('RGB',(1664,504),raw);hashes.append(hashlib.sha256(raw).hexdigest());headers.append(hashlib.sha256(im.crop((0,0,1664,36)).tobytes()).hexdigest())
   pair=Image.new('RGB',(2*width,504-y0));pair.paste(im.crop((x0,y0,x1,504)),(0,0));pair.paste(im.crop((832+x0,y0,832+x1,504)),(width,0))
   tile=Image.new('RGB',(tw,th),'#0a111c');tile.paste(pair.resize((tw,th-24)),(0,24));ImageDraw.Draw(tile).text((8,3),f'raw{104+i} / OmniRe | ReCam',font=font,fill='#8cddc0')
   sheet.paste(tile,((i%4)*tw,(i//4)*th))
   if i%5==0:road.paste(im.resize((832,252)),(((i//5)%2)*832,((i//5)//2)*252))
  assert not p.stdout.read(1);err=p.stderr.read();assert p.wait()==0,err
  assert len(set(headers))==40,'Frame titles did not advance across the native video'
  sheet.save(out/(case['case']+'_vehicle40.jpg'),quality=93,subsampling=0);road.save(out/(case['case']+'_scene8.jpg'),quality=93,subsampling=0)
  rows.append(dict(case=case['case'],frames_decoded=40,distinct_frame_headers=40,decoded_rgb_sha256=hashes,source='independent FFmpeg decode of delivered CRF12 video'))
 (out/'sheet_provenance.json').write_text(json.dumps(dict(status='160_FRAMES_INDEPENDENTLY_DECODED',cases=rows,scientific_quality_score=None),indent=2)+'\n')
 print([dict(case=x['case'],frames=x['frames_decoded'],distinct_headers=x['distinct_frame_headers']) for x in rows])
if __name__=='__main__':main()
