from pathlib import Path
import os,sys,json,math,subprocess,base64
root=Path(__file__).resolve().parents[1]
os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
import cv2,numpy as np,torch,timm,joblib,mediapipe as mp,imageio_ffmpeg
from torch import nn
from scipy.special import expit
ff=imageio_ffmpeg.get_ffmpeg_exe()
model_file=root/'data/face_landmarker.task'
params=json.loads((root/'results/08d/model.json').read_text())
SEED=42
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_num_threads(3)
cv2.setNumThreads(1)
NAME='vit_tiny_patch16_224.augreg_in21k_ft_in1k'
torch.manual_seed(SEED)
net=timm.create_model(NAME,pretrained=False,num_classes=0)
net.reset_classifier(1)
net.to(device)
mu=torch.tensor(net.pretrained_cfg['mean'],device=device).view(1,3,1,1)
sd=torch.tensor(net.pretrained_cfg['std'],device=device).view(1,3,1,1)

WIDTH,SHIFT = 40,10
def windows(items):
    all_v,all_a=[],[]
    for item in items:
        v,a=data[item['path']]
        def standard(x):
            return np.clip((x-x.mean(0))/np.maximum(x.std(0),1e-5),-5,5)
        v,a=standard(v),standard(a)
        starts=np.linspace(SHIFT,len(v)-WIDTH-SHIFT,6).round().astype(int)
        for t in starts:
            all_v.append(v[t:t+WIDTH])
            all_a.append([a[t+k:t+k+WIDTH] for k in (-SHIFT,0,SHIFT)])
    return [torch.tensor(np.asarray(arr),dtype=torch.float32,device=device) for arr in (all_v,all_a)]

def branch(n):
    return nn.Sequential(nn.Conv1d(n,48,5,padding=2),nn.GroupNorm(6,48),nn.GELU(),
                         nn.Conv1d(48,48,5,padding=2),nn.GELU(),nn.Conv1d(48,32,3,padding=1))
class Sync(nn.Module):
    def __init__(self):
        super().__init__()
        self.lip=branch(6)
        self.audio=branch(32)
    def forward(self,v,a):
        lv=nn.functional.normalize(self.lip(v.transpose(1,2)),dim=1)
        av=nn.functional.normalize(self.audio(a.flatten(0,1).transpose(1,2)),dim=1)
        sim=(lv[:,None]*av.reshape(-1,3,32,WIDTH)).sum(2)
        return 12*sim[:,:,4:-4].mean(-1)


sync=Sync().to(device)
def weights(name):
    return torch.load(root/'models'/name,map_location='cpu',weights_only=True)
ck=weights('en_iyi_vit.pt')
if ck['epoch']!=16 or ck['model']!=NAME: raise RuntimeError('08C ağırlıkları farklı')
net.load_state_dict(ck['state'])
del ck
sync.load_state_dict(weights('senkron07.pt')['state'])
net.eval()
sync.eval()
audio_models=joblib.load(root/'models/audio.joblib')
data={}
options = mp.tasks.vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(model_file)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,num_faces=1,output_face_blendshapes=False)
class Reject(Exception):
    pass

def decode(path,extra,dtype):
    cmd=[ff,'-hide_banner','-loglevel','error','-nostdin','-copyts','-start_at_zero','-protocol_whitelist','file,pipe','-f','mov','-i',str(path),'-t','8']+extra+['pipe:1']
    p = subprocess.run(cmd,capture_output=True,timeout=75,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    if p.returncode or not p.stdout:
        raise Reject('akış_okunamadı')
    return np.frombuffer(p.stdout,dtype=dtype)


def spectral(path):
    a=decode(path,['-map','0:a:0','-ar','16000','-ac','1','-f','f32le'],'<f4')
    if len(a)<16000 or a.std()<1e-5: raise Reject('ses')
    frames=np.lib.stride_tricks.sliding_window_view(a,512)[::160]
    power=np.abs(np.fft.rfft(frames*np.hanning(512),axis=1))[:,1:]**2
    energy=power.sum(1)
    power=power[energy>energy.max()*1e-4]
    if len(power)<10: raise Reject('sessiz')
    logp=np.log(1e-10+power/power.sum(1,keepdims=True))
    return np.concatenate([logp.mean(0),logp.std(0),np.abs(np.diff(logp,axis=0)).mean(0)]).astype('float32')
def crops(path,detector):
    vf='fps=3,scale=640:640:force_original_aspect_ratio=decrease,pad=640:640:(ow-iw)/2:(oh-ih)/2'
    frames=decode(path,['-map','0:v:0','-vf',vf,'-pix_fmt','rgb24','-f','rawvideo'],np.uint8).reshape(-1,640,640,3)
    faces=[]; times=[]
    for ix in np.linspace(0,len(frames)-1,min(len(frames),12)).round().astype(int):
        im=frames[ix]
        res=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=im))
        if not res.face_landmarks:continue
        pts=np.array([(p.x,p.y) for p in res.face_landmarks[0]])*640
        lo,hi=pts.min(0),pts.max(0)
        n=min(640,round(1.26*max(hi-lo)))
        if n<60:continue
        x0,y0=np.clip(np.rint((lo+hi-n)/2),0,640-n).astype(int)
        times.append(float((ix+.5)/3))
        faces.append(cv2.resize(im[y0:y0+n,x0:x0+n],(224,224),interpolation=cv2.INTER_AREA))
    if len(faces)<3:raise Reject('yüz')
    indices=np.linspace(0,len(faces)-1,6).round().astype(int)
    return np.stack(faces)[indices],np.array(times)[indices]

lip_options= mp.tasks.vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(model_file)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,num_faces=1,output_face_blendshapes=False)

def lips(path):
    audio = decode(path,['-map','0:a:0','-af','aresample=16000:async=1:first_pts=0','-ac','1','-f','f32le'],'<f4')
    vf='fps=25:start_time=0,scale=384:384:force_original_aspect_ratio=decrease,pad=384:384:(ow-iw)/2:(oh-ih)/2'
    frames = decode(path,['-map','0:v:0','-vf',vf,'-pix_fmt','rgb24','-f','rawvideo'],np.uint8).reshape(-1,384,384,3)
    n = min(len(audio)//640,len(frames),200)
    if n<75:
        raise Reject('kısa')
    mouth=np.full((n,6),np.nan)
    with mp.tasks.vision.FaceLandmarker.create_from_options(lip_options) as face:
        for i in range(n):
            img=mp.Image(image_format=mp.ImageFormat.SRGB,data=frames[i])
            res=face.detect_for_video(img,40*i)
            if not res.face_landmarks:
                continue
            lm=res.face_landmarks[0]
            def dist(a,b):
                return math.hypot(lm[a].x-lm[b].x,lm[a].y-lm[b].y)
            span=dist(33,263)
            if span>.06:
                mouth[i]=[dist(a,b)/span for a,b in [(13,14),(78,308),(82,87),(312,317),(0,17),(61,291)]]
    ids=np.flatnonzero(np.isfinite(mouth).all(1))
    if len(ids)<.90*n:
        raise Reject('yüz_yetersiz')
    # Uzun boşlukların üzerinden interpolasyon yapma.
    ids=max(np.split(ids,np.flatnonzero(np.diff(ids)>4)+1),key=len)
    grid=np.arange(ids[0],ids[-1]+1)
    if len(grid)<75:
        raise Reject('takip_kesintili')
    v=np.stack([np.interp(grid,ids,c[ids]) for c in mouth.T],axis=1).astype('float32')
    a=audio[640*grid[0]:640*(grid[-1]+1)].copy()
    if not np.isfinite(a).all() or a.std()<1e-4:
        raise Reject('ses_yetersiz')
    if v[:,0].std()<.002:
        raise Reject('dudak_hareketsiz')
    # 32 logaritmik frekans bandı, her video karesine bir ses vektörü
    spec=abs(np.fft.rfft(a.reshape(-1,640)*np.hanning(640),axis=1))**2
    edges=np.rint(np.geomspace(8,311,33)-6).astype(int)
    bands=np.stack([np.log(1e-8+spec[:,l:h].mean(1)) for l,h in zip(edges,edges[1:])],axis=1)

    return v,bands.astype('float32')
def batch(images):
    x=torch.tensor(images,device=device).permute(0,3,1,2).float()/255
    return (x-mu)/sd


def jpeg(rgb):
    encoded=cv2.imencode('.jpg',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,94])[1]
    return 'data:image/jpeg;base64,'+base64.b64encode(encoded).decode('ascii')

def heat(face,logit):
    # 49 independent perturbations, positive change in image logit
    blurred=cv2.GaussianBlur(face,(31,31),9)
    variants=np.repeat(face[None],49,axis=0)
    for i in range(49):
        y,x=32*(i//7),32*(i%7)
        variants[i,y:y+32,x:x+32]=blurred[y:y+32,x:x+32]
    changed=torch.cat([net(batch(variants[j:j+16])).flatten() for j in range(0,49,16)])
    return np.maximum(0,logit-changed.cpu().numpy()).reshape(7,7)

def combine(video,audio,margin):
    z=(np.array([video,audio,margin])-params['center'])/params['scale']
    return float(expit(z@params['beta']+params['bias']))

@torch.inference_mode()
def analyze(path):
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
        faces,times=crops(path,detector)
    logits=net(batch(faces)).flatten().cpu().numpy()
    video=float(expit(logits.mean()))
    audio=margin=score=None
    reason=''
    try:
        spec=spectral(path)
        audio=float(np.mean([m.predict_proba(spec[None])[0,1] for m in audio_models]))
        data['clip']=lips(path)
        v,a=windows([{'path':'clip'}])
        scores=sync(v,a).reshape(6,3).mean(0).cpu().numpy()
        margin=float(scores[1]-max(scores[0],scores[2]))
        score=combine(video,audio,margin)
    except Reject as e:
        reason={'kısa':'Senkron analizi için en az 3 saniye gerekli.','akış_okunamadı':'Ses kanalı bulunamadı veya okunamadı.',
                'dudak_hareketsiz':'Yeterli dudak hareketi yok.','ses':'Ses kaydı yetersiz.','sessiz':'Yeterli ses yok.',
                'ses_yetersiz':'Ses seviyesi yetersiz.'}.get(str(e),'Dudak hareketi sürekli izlenemedi.')
    finally:data.clear()
    maps=np.stack([heat(face,s) for face,s in zip(faces,logits)])
    peak=max(float(maps.max()),1e-5)
    frames=[]
    for f,t,logit,m in zip(faces,times,logits,maps):
        strength=cv2.resize(m/peak,(224,224),interpolation=cv2.INTER_LINEAR)
        paint=cv2.cvtColor(cv2.applyColorMap((strength*255).astype('uint8'),cv2.COLORMAP_INFERNO),cv2.COLOR_BGR2RGB)
        alpha=(.80*np.sqrt(strength))[...,None]
        overlay=np.uint8(f*(1-alpha)+paint*alpha)
        frames.append(dict(raw=jpeg(f),heat=jpeg(overlay),time=round(float(t),2),p=float(expit(logit)),delta=float(m.max())))
    return dict(score=score,threshold=params['threshold'],video=video,audio=audio,margin=margin,frames=frames,reason=reason)

