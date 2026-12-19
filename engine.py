from pathlib import Path
import ranker
import base64,functools,json,subprocess,shutil,threading
import numpy as np
import cv2 as cv
import onnxruntime as ort
ort.disable_telemetry_events()

ROOT=Path(__file__).resolve().parent
SHARED=ROOT/'Shared'
FF=shutil.which('ffmpeg') or '/opt/homebrew/bin/ffmpeg'
lock=threading.Lock()
@functools.cache
def model():
    options=ort.SessionOptions()
    options.intra_op_num_threads=4
    return ort.InferenceSession(str(ROOT/'lipread_ctc.int8.onnx'),options,providers=['CPUExecutionProvider']),json.loads((ROOT/'tokens.json').read_text())

def clips():
    if SHARED.is_symlink() or not SHARED.is_dir(): return []
    return sorted(p.name for p in SHARED.iterdir() if p.is_file() and not p.is_symlink() and p.suffix.lower() in {'.mp4','.mov','.m4v','.webm'} and not p.name.startswith('.'))

def mouth_transform(track,i):
    """Follow head motion immediately while averaging the relative mouth position."""
    smooth=track[max(0,i-6):i+7].mean(0)
    target=np.array([[102,94],[156,94],[128,128],[129,158]],float)
    a=smooth-smooth.mean(0)
    b=target-target.mean(0)
    energy=(a*a).sum()
    if energy<1:
        raise ValueError('Facial landmarks too close for stable alignment.')
    s=(a*b).sum()/energy
    r=(a[:,0]@b[:,1]-a[:,1]@b[:,0])/energy
    matrix=np.array([[s,-r],[r,s]])
    center=track[i].mean(0)+a[3]
    # Allow more space under the lower lip as the jaw opens.
    return np.c_[matrix,[44,40]-matrix@center]


def locate(detector,frame,scale=1):
    """Return a single YuNet observation in the original 640 by 480 coordinate space."""
    faces=detector.detect(frame)[1]
    if faces is None:
        return None
    valid=[f for f in faces if f[2]*scale>=65]
    if len(valid)>1:
        raise ValueError('Multiple faces detected. Crop to one consenting speaker.')
    if not valid:
        return None
    face=valid[0].copy()
    face[:14]*=scale
    return face


def analyze(path,start=0.,duration=10.,*,diagnostics=False):
    if not (0<=start<=86400 and 1<=duration<=20): raise ValueError('Use a start time in seconds and a length of 1–20 seconds.')
    with lock:
        cmd=[FF,'-nostdin','-loglevel','error','-protocol_whitelist','file','-format_whitelist','mov,matroska,webm','-ss',str(start),'-i',str(path),'-an','-t',str(duration),'-vf','fps=25,scale=640:480:force_original_aspect_ratio=decrease,pad=640:480:(ow-iw)/2:(oh-ih)/2','-pix_fmt','bgr24','-f','rawvideo','pipe:1']
        detector=cv.FaceDetectorYN.create(str(ROOT/'face.onnx'),'',(640,480),.78)
        smaller=cv.FaceDetectorYN.create(str(ROOT/'face.onnx'),'',(320,240),.78)
        recovered=0
        frames=[]; landmarks=[]; detections=[]
        with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL) as proc:
            try:
                for _ in range(round(duration*25)):
                    data=proc.stdout.read(640*480*3)
                    if len(data)!=640*480*3: break
                    frame=np.frombuffer(data,np.uint8).reshape(480,640,3)
                    frames.append(cv.cvtColor(frame,cv.COLOR_BGR2GRAY))
                    f=locate(detector,frame)
                    if f is None:
                        # A large face can exceed the detector's useful scale.
                        f=locate(smaller,cv.resize(frame,(320,240),interpolation=cv.INTER_AREA),2)
                        recovered+=int(f is not None)
                    if diagnostics:
                        detections.append([round(float(v),2) for v in f[:14]] if f is not None else None)
                    if f is None:
                        landmarks.append(None)
                        continue
                    landmarks.append(np.array([f[4:6],f[6:8],f[8:10],(f[10:12]+f[12:14])/2]))
            finally:
                if proc.poll() is None: proc.kill()
        n=len(frames)
        if n<12: raise ValueError('No usable video at this time. Try a longer MP4 or MOV clip.')
        good=[i for i,x in enumerate(landmarks) if x is not None]
        if len(good)<.8*n or max(np.diff([-1,*good,n]))>10: raise ValueError('Face tracking lost. Use a brighter, closer view of one speaker.')
        points=np.array([landmarks[i] for i in good]).reshape(len(good),8)
        track=np.stack([np.interp(np.arange(n),good,c) for c in points.T],1).reshape(n,4,2)
        crops=[cv.warpAffine(frame,mouth_transform(track,i),(88,88))
               for i,frame in enumerate(frames)]
        x=np.array(crops,dtype=np.float32)
        change=np.abs(np.diff(x[:,28:60,16:72],axis=0)).mean((1,2))
        motion=[round(float(change[j:j+5].mean()),2) for j in range(0,n-1,5)]
        session,tokens=model()
        pred=session.run(['log_probs'],{'video':((x/255-.421)/.165)[None,None]})[0].reshape(n,-1)
        decoded=decode(pred,tokens,start) if np.mean(change)>1 else dict(
            hypothesis='',visual_only='',decoder='motion_gate',emissions=[])
        result=dict(**decoded,start=start,seconds=n/25,recovered_frames=recovered,
                    face_coverage=round(len(good)/n,3),motion_per_200ms=motion,
                    warning='Unverified visual estimate. Language ranking can favor common phrases. Motion includes lighting and camera changes. Times are approximate.')

        if diagnostics:
            # Tile the exact aligned inputs for playback without sending the full source back.
            sheet=np.zeros(((n+19)//20*88,20*88),dtype=np.uint8)
            for i,crop in enumerate(crops):
                row,col=divmod(i,20)
                sheet[row*88:(row+1)*88,col*88:(col+1)*88]=crop
            ok,encoded=cv.imencode('.png',sheet)
            if not ok: raise ValueError('Could not prepare the mouth preview.')
            result['display']=dict(fps=25,detections=detections,columns=20,
                sheet=base64.b64encode(encoded).decode('ascii'),
                change=[0]+np.round(change,3).tolist())
        return result


def decode(pred,tokens,start=0.):
    greedy=[]
    prev=-1
    for i,k in enumerate(pred.argmax(1)):
        if k!=prev and k not in (0,len(tokens)-1):
            greedy.append((i,int(k)))
        prev=k

    def phrase(path):
        return ''.join(tokens[k] for _,k in path).replace('▁',' ').strip()

    ranked=None
    if greedy and all((ROOT/f).is_file() for f in ('tokenizer.json','decoder_model_quantized.onnx')):
        ranked=ranker.rerank(pred,tokens)
    path=ranked or greedy
    return dict(hypothesis=phrase(path),visual_only=phrase(greedy),
                decoder='ctc_distilgpt2' if ranked else 'greedy',
                emissions=[dict(second=round(start+i/25,2),piece=tokens[k].replace('▁',' '))
                           for i,k in path])
