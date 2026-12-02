"""Reproducible temporal-head training with frozen cached features; saves a NEW checkpoint."""
import argparse
import json
import random
from expression_core import *
from dataset_tools import audit

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--preprocessing',choices=['full_frame','fixed_face'],default='fixed_face')
    p.add_argument('--output',default=str(ROOT/'models/face_sequence_model.pt'))
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    if a.epochs<1: p.error('epochs must be positive')
    output=Path(a.output).resolve()
    if output.exists(): p.error('Output exists. Choose a new --output path to preserve checkpoints.')
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    model=load_model(); model.preprocess_mode=a.preprocessing
    for param in model.backbone.parameters(): param.requires_grad=False
    # Reset only the head. Original backbone provenance remains unknown; label results accordingly.
    model.gru.reset_parameters(); model.classifier.reset_parameters()
    features=[]; labels=[]; actors=[]; skipped=[]
    for row in audit()['sequences']:
        if row['actor']=='Emotions6' or not row['class']: continue
        try:
            frames=read_frames(sample_sequence(folder_frames(ROOT/row['folder'])))
            x=preprocess(frames,a.preprocessing).to(DEVICE)
            with torch.inference_mode(): f=model.backbone(x.reshape(SEQ_LEN,3,224,224)).cpu()
            features.append(f); labels.append(CLASSES.index(row['class'])); actors.append(row['actor'])
        except (ValueError,cv2.error) as exc: skipped.append({'folder':row['folder'],'reason':str(exc)})
        if (len(features)+len(skipped))%25==0: print(f'Prepared {len(features)}; skipped {len(skipped)}',flush=True)
    x=torch.stack(features).to(DEVICE); y=torch.tensor(labels,device=DEVICE)
    train=torch.tensor([i for i,v in enumerate(actors) if v!='Emotions5'],device=DEVICE)
    val=torch.tensor([i for i,v in enumerate(actors) if v=='Emotions5'],device=DEVICE)
    if not len(train) or not len(val): raise ValueError('Empty training or development set')
    opt=torch.optim.Adam(list(model.gru.parameters())+list(model.classifier.parameters()),lr=.001)
    lossfn=nn.CrossEntropyLoss(); history=[]
    for epoch in range(a.epochs):
        model.gru.train(); model.classifier.train(); order=train[torch.randperm(len(train),device=DEVICE)]
        losses=[]
        for ids in order.split(16):
            opt.zero_grad(); _,h=model.gru(x[ids]); logits=model.classifier(h.squeeze(0))
            loss=lossfn(logits,y[ids]); loss.backward(); opt.step(); losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            _,h=model.gru(x[val]); acc=float((model.classifier(h.squeeze(0)).argmax(1)==y[val]).float().mean())
        history.append({'epoch':epoch+1,'loss':float(np.mean(losses)),'development_accuracy':acc})
        print(f'Epoch {epoch+1}/{a.epochs}: loss {np.mean(losses):.3f}, development accuracy {acc:.1%}',flush=True)
    metadata={'classes':CLASSES,'preprocessing':a.preprocessing,'seed':a.seed,'epochs':a.epochs,
      'training_actors':['Emotions1','Emotions2','Emotions3','Emotions4'],'development_actor':'Emotions5',
      'train_sequences':len(train),'development_sequences':len(val),
      'provenance':'Backbone reused from original checkpoint of unverified provenance. Development results are not an independent test.',
      'skipped':skipped,'history':history}
    output.parent.mkdir(exist_ok=True,parents=True)
    torch.save({'state_dict':model.cpu().state_dict(),'metadata':metadata},output)
    (ROOT/'reports/training.json').write_text(json.dumps(metadata,indent=2))
    print(f'Saved {output}')
if __name__=='__main__': main()
