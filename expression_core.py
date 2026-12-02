"""Shared offline inference; original checkpoint preprocessing is preserved."""
from pathlib import Path
import re
import time
import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent
CLASSES = ['agree_continue','clueless','confusion','disagree','disgust','happy','pleasant_surprise','sad','thinking_memory']
LABELS = ['Agreement','Clueless','Confusion','Disagreement','Disgust','Happy','Pleasant surprise','Sad','Thinking']
SEQ_LEN = 8
DEVICE = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
DEFAULT_MODEL = ROOT / 'expression_sequence_model.pt'
TRANSFORM = transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])

class SequenceExpressionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone=models.resnet18(weights=None)
        self.backbone.fc=nn.Identity()
        self.gru=nn.GRU(512,128,batch_first=True)
        self.classifier=nn.Linear(128,len(CLASSES))

    def forward(self,x):
        b,t,c,h,w=x.shape
        feats=self.backbone(x.reshape(b*t,c,h,w)).reshape(b,t,-1)
        _,hidden=self.gru(feats)
        return self.classifier(hidden.squeeze(0))

def load_model(path=DEFAULT_MODEL):
    path=Path(path).expanduser()
    if not path.is_file(): raise ValueError(f'Model missing: {path}')
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    metadata=checkpoint.get('metadata',{})
    if metadata and metadata.get('classes')!=CLASSES: raise ValueError('Checkpoint class order does not match.')
    model=SequenceExpressionModel()
    model.load_state_dict(checkpoint.get('state_dict',checkpoint))
    model.metadata=metadata
    model.preprocess_mode=metadata.get('preprocessing','full_frame')
    if model.preprocess_mode not in ('full_frame','fixed_face'): raise ValueError('Unsupported preprocessing.')
    return model.to(DEVICE).eval()

def natural_key(path):
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r'(\d+)',str(path))]

def sample_sequence(paths,n=SEQ_LEN):
    paths=sorted(paths,key=natural_key)
    if len(paths)<2: raise ValueError('At least two readable frames are required.')
    return [paths[round(i*(len(paths)-1)/(n-1))] for i in range(n)] if len(paths)>n else paths

def folder_frames(folder):
    folder=Path(folder).expanduser()
    if not folder.is_dir(): raise ValueError(f'Folder does not exist: {folder}')
    return sorted([p for p in folder.iterdir() if p.suffix.lower() in ('.png','.jpg','.jpeg')],key=natural_key)

def read_frames(paths):
    images=[]
    for path in paths:
        frame=cv2.imread(str(path))
        if frame is None: raise ValueError(f'Unreadable image: {path}')
        images.append(frame)
    return images

def face_box(frame):
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    for name in ('haarcascade_frontalface_default.xml','haarcascade_profileface.xml'):
        detector=cv2.CascadeClassifier(cv2.data.haarcascades+name)
        boxes=detector.detectMultiScale(gray,1.1,5,minSize=(60,60))
        if len(boxes): return tuple(int(v) for v in max(boxes,key=lambda b:b[2]*b[3]))
    return None

def preprocess(frames,mode='full_frame'):
    if len(frames)<2: raise ValueError('At least two frames are required.')
    shape=frames[0].shape
    if any(f.shape!=shape for f in frames): raise ValueError('All frames must have the same dimensions.')
    if mode=='fixed_face':
        box=face_box(frames[0])
        if box is None: raise ValueError('No face in starting frame. Face the camera and improve lighting.')
        x,y,w,h=box; pad=int(.2*w)
        frames=[f[max(0,y-pad):min(shape[0],y+h+pad),max(0,x-pad):min(shape[1],x+w+pad)] for f in frames]
    elif mode!='full_frame': raise ValueError('Unknown preprocessing mode.')
    imgs=[TRANSFORM(Image.fromarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB))) for f in frames[:SEQ_LEN]]
    imgs += [imgs[-1]]*(SEQ_LEN-len(imgs))
    seq=torch.stack(imgs)
    return (seq-seq[:1]).unsqueeze(0)

def predict_frames(frames,model):
    start=time.perf_counter()
    x=preprocess(frames,model.preprocess_mode).to(DEVICE)
    with torch.inference_mode(): probs=model(x).softmax(1)[0].cpu().numpy()
    order=np.argsort(probs)[::-1]
    return {'prediction':CLASSES[order[0]],'label':LABELS[order[0]],'score':float(probs[order[0]]),
       'probabilities':dict(zip(CLASSES,map(float,probs))),
       'top3':[(LABELS[i],float(probs[i])) for i in order[:3]],
       'tentative':bool(probs[order[0]]<.35 or probs[order[0]]-probs[order[1]]<.1),
       'seconds':time.perf_counter()-start,'device':DEVICE}

def motion_metrics(frames):
    if len(frames)<2: return None
    box=face_box(frames[0])
    if box is None: return None
    x,y,w,h=box
    grays=[cv2.resize(cv2.cvtColor(f[y:y+h,x:x+w],cv2.COLOR_BGR2GRAY),(200,200)) for f in frames]
    pairs=[]
    for a,b in zip(grays,grays[1:]):
        flow=cv2.calcOpticalFlowFarneback(a,b,None,.5,3,15,3,5,1.2,0)
        mag=np.linalg.norm(flow,axis=2)
        pairs.append({'brow':float(mag[:70].mean()),'mouth':float(mag[110:].mean())})
    return {'brow':float(np.mean([p['brow'] for p in pairs])),
            'mouth':float(np.mean([p['mouth'] for p in pairs])),'pairs':pairs}

def temporal_sensitivity(frames,model):
    """Replace non-reference slots with neutral; sensitivity, not causal explanation."""
    x=preprocess(frames,model.preprocess_mode).to(DEVICE)
    with torch.inference_mode():
        p=model(x).softmax(1)[0]; target=int(p.argmax()); base=float(p[target]); drops=[]
        for slot in range(1,SEQ_LEN):
            changed=x.clone(); changed[:,slot]=0
            drops.append({'frame':slot+1,'score_drop':base-float(model(changed).softmax(1)[0,target])})
    return drops
