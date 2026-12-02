"""Offline command-line prediction."""
import argparse
import json
from expression_core import *
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder'); p.add_argument('--model',default=str(DEFAULT_MODEL)); a=p.parse_args()
    try:
        frames=read_frames(sample_sequence(folder_frames(a.folder)))
        result=predict_frames(frames,load_model(a.model))
        result['supporting_motion']=motion_metrics(frames)
        result['notice']='Uncalibrated model scores. Motion analysis is independent of the model.'
        print(json.dumps(result,indent=2))
    except (ValueError,RuntimeError,OSError) as exc: p.exit(1,f'Cannot predict: {exc}\n')
if __name__=='__main__': main()
