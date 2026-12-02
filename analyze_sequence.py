"""Independent motion measurement; does not infer expression from magnitude."""
import argparse
import json
from expression_core import folder_frames,sample_sequence,read_frames,motion_metrics
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('folder'); a=p.parse_args()
    try:
        print(json.dumps(motion_metrics(read_frames(sample_sequence(folder_frames(a.folder)))),indent=2))
        print('Approximate regions: head motion and lighting can affect these measurements.')
    except (ValueError,OSError) as exc: p.exit(1,str(exc)+'\n')
