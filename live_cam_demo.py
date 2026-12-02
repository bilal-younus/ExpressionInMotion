"""Triggered local webcam demo. Frames are processed in memory and not saved."""
import argparse
import math
import time
from expression_core import *

def overlay(frame,lines):
    height=min(frame.shape[0],40+30*len(lines))
    layer=frame.copy(); cv2.rectangle(layer,(0,0),(frame.shape[1],height),(18,26,38),-1)
    cv2.addWeighted(layer,.85,frame,.15,0,frame)
    for i,line in enumerate(lines):
        cv2.putText(frame,line,(15,28+30*i),cv2.FONT_HERSHEY_SIMPLEX,.58,(235,240,245),1,cv2.LINE_AA)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--camera',type=int,default=0); p.add_argument('--duration',type=float,default=3.)
    p.add_argument('--model',default=str(DEFAULT_MODEL)); a=p.parse_args()
    if not 1<=a.duration<=10: p.error('--duration must be between 1 and 10 seconds')
    try: model=load_model(a.model)
    except (ValueError,RuntimeError,OSError) as exc: p.exit(1,str(exc)+'\n')
    cap=cv2.VideoCapture(a.camera)
    if not cap.isOpened():
        cap.release()
        p.exit(1,'Cannot open camera. Enable Terminal camera access in System Settings > Privacy & Security > Camera, close other camera apps, and retry. Try --camera 1 if needed.\n')
    state='idle'; frames=[]; times=[]; result=None; motion=None; message=''; started=0
    title='Expression in Motion | SPACE capture | Q quit'
    try:
        while True:
            ok,frame=cap.read()
            if not ok: print('Camera stopped delivering frames.'); break
            now=time.monotonic(); display=frame.copy()
            # Detection on a downscaled frame keeps the preview responsive.
            small=cv2.resize(frame,(320,round(frame.shape[0]*320/frame.shape[1])))
            found=face_box(small)
            if found:
                scale=frame.shape[1]/320; x,y,w,h=[int(v*scale) for v in found]
                cv2.rectangle(display,(x,y),(x+w,y+h),(75,210,150),2)
            lines=['Expression in Motion | local prototype',f'Input: {model.preprocess_mode} | {DEVICE} | Q: quit']
            if state=='countdown':
                remaining=2-(now-started)
                lines += [f'Hold neutral. Starting in {max(0,math.ceil(remaining))}...']
                if remaining<=0:
                    if not found:
                        state='idle'; message='No face detected. Improve light and face the camera.'
                    else:
                        state='capturing'; started=now; frames=[frame.copy()]; times=[now]
            elif state=='capturing':
                elapsed=now-started
                if len(frames)<SEQ_LEN and elapsed>=len(frames)*a.duration/(SEQ_LEN-1):
                    frames.append(frame.copy()); times.append(now)
                lines += [f'Perform expression: {len(frames)}/{SEQ_LEN} frames | {elapsed:.1f}s',
                          'Keep your head still. Neutral -> expression -> relax.']
                if len(frames)==SEQ_LEN:
                    try:
                        if max(np.diff(times))>2*a.duration/(SEQ_LEN-1):
                            raise ValueError('Capture stalled. Close heavy apps and retry.')
                        result=predict_frames(frames,model); motion=motion_metrics(frames)
                        message=''; state='result'
                    except (ValueError,RuntimeError,cv2.error) as exc:
                        state='idle'; message=str(exc)
                elif elapsed>a.duration+2:
                    state='idle'; message='Capture incomplete. Please retry.'
            elif state=='result':
                lines += [f"{name}: {score:.1%}" for name,score in result['top3']]
                lines += ['Tentative result' if result['tentative'] else 'Model scores are uncalibrated; may be wrong.']
                if motion: lines += [f"Independent flow: brow {motion['brow']:.2f} | mouth {motion['mouth']:.2f}"]
                lines += ['SPACE: try again | No neutral or unknown class']
            else:
                lines += ['SPACE: 2-second countdown, then capture', 'Sit close, face forward, use steady light.']
                if message: lines += [message[:95]]
            overlay(display,lines); cv2.imshow(title,display)
            key=cv2.waitKey(1)&0xff
            if key in (ord('q'),27): break
            if key==ord(' ') and state in ('idle','result'):
                state='countdown'; started=now; frames=[]; times=[]; result=None; motion=None
            if cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1: break
    finally:
        cap.release(); cv2.destroyAllWindows()
if __name__=='__main__': main()
