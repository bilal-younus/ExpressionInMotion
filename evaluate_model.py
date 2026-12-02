"""Local sequence audit of a checkpoint, not a certified held-out benchmark."""
import argparse
import hashlib
import json
import numpy as np
from expression_core import *
from dataset_tools import audit

def metrics(rows):
    cm=np.zeros((9,9),dtype=int)
    for r in rows: cm[CLASSES.index(r['class']),CLASSES.index(r['prediction'])]+=1
    f1=[]
    for i in range(9):
        denominator=int(cm[i,:].sum()+cm[:,i].sum())
        f1.append(2*int(cm[i,i])/denominator if denominator else 0.)
    return {'count':len(rows),'accuracy':float(cm.trace()/max(cm.sum(),1)),
            'macro_f1':float(np.mean(f1)),'confusion_matrix':cm.tolist(),'classes':CLASSES}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default=str(DEFAULT_MODEL)); p.add_argument('--output',default='evaluation.json')
    a=p.parse_args(); model=load_model(a.model); rows=[]; skipped=[]
    for row in audit()['sequences']:
        if row['actor']=='Emotions6' or not row['class']: continue
        frames=read_frames(sample_sequence(folder_frames(ROOT/row['folder'])))
        try:
            result=predict_frames(frames,model)
        except (ValueError,cv2.error) as exc:
            skipped.append({'folder':row['folder'],'reason':str(exc)})
            continue
        rows.append({**row,**result,'correct':result['prediction']==row['class']})
        if len(rows)%25==0: print(f'Evaluated {len(rows)} sequences',flush=True)
    report={'notice':'Local checkpoint audit. Original checkpoint has no training provenance; aggregate includes likely training examples. Do not report as unseen-person accuracy.',
      'checkpoint':Path(a.model).name,'sha256':hashlib.sha256(Path(a.model).read_bytes()).hexdigest(),
      'overall':metrics(rows),'by_actor':{actor:metrics([r for r in rows if r['actor']==actor]) for actor in sorted({r['actor'] for r in rows})},
      'results':rows,'skipped':skipped,'metadata':model.metadata}
    (ROOT/'reports'/a.output).write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='results'},indent=2))
if __name__=='__main__': main()
