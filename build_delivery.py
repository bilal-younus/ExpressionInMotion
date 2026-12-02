"""Build a private offline demo and a separate code-only ZIP (no database images)."""
import base64
import html
import importlib.metadata
import io
import json
import zipfile
from expression_core import ROOT,folder_frames,sample_sequence,Image

def main():
    report=json.loads((ROOT/'reports/evaluation.json').read_text())
    chosen=['Emotions1/agree_continue/cam1','Emotions1/happy/cam1','Emotions5/agree_continue/cam1']
    cards=[]
    for folder in chosen:
        row=next(r for r in report['results'] if r['folder']==folder)
        imgs=[]
        for i,path in enumerate(sample_sequence(folder_frames(ROOT/folder))):
            with Image.open(path) as im:
                im=im.convert('RGB'); im.thumbnail((320,240)); buf=io.BytesIO(); im.save(buf,format='JPEG',quality=85)
            src=base64.b64encode(buf.getvalue()).decode()
            imgs.append(f'<figure><img src="data:image/jpeg;base64,{src}" alt="Recorded frame {i+1}"><figcaption>{i+1}</figcaption></figure>')
        bars=''.join(f'<div class="barrow"><span>{html.escape(k)}</span><meter min="0" max="1" value="{v}"></meter><b>{v:.1%}</b></div>' for k,v in row['top3'])
        status='MATCH' if row['correct'] else 'MISMATCH — HIGH SCORE CAN BE WRONG'
        cards.append(f'<section><small>{status}</small><h2>{html.escape(folder)}</h2><p>Recorded label: <b>{row["class"]}</b> · Predicted: <b>{row["label"]}</b></p><div class="frames">{"".join(imgs)}</div>{bars}</section>')
    table=''.join(f'<tr><td>{actor}</td><td>{m["count"]}</td><td>{m["accuracy"]:.1%}</td><td>{m["macro_f1"]:.3f}</td></tr>' for actor,m in report['by_actor'].items())
    document='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Expression in Motion — offline demo</title>
<style>body{font:18px/1.6 system-ui;background:#0b1420;color:#e8eef5;margin:0}main{max-width:1100px;margin:auto;padding:40px 24px}h1{font-size:58px;line-height:1.1;letter-spacing:-2px}h2{font-size:25px}small{color:#53d5b2;letter-spacing:1px}section{background:#142336;padding:25px;margin:25px 0;border-radius:16px}.frames{display:grid;grid-template-columns:repeat(8,1fr);gap:8px}figure{margin:0}img{width:100%;border-radius:8px}figcaption{text-align:center;color:#9caec4}.barrow{display:grid;grid-template-columns:190px 1fr 80px;gap:12px;margin:10px 0}meter{width:100%;height:26px}table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:10px;border-bottom:1px solid #345}p{max-width:900px}.notice{border-left:4px solid #efb45a;padding:15px;background:#29291f}a{color:#53d5b2}@media(max-width:700px){.frames{grid-template-columns:repeat(4,1fr)}h1{font-size:40px}.barrow{grid-template-columns:120px 1fr 60px}}@media print{body{background:white;color:black}section{background:#eee;break-inside:avoid}}</style>
<main><small>LOCAL STUDENT PROTOTYPE · MPI FACIAL EXPRESSIONS</small><h1>Expression in Motion</h1><p>Exploring conversational facial expressions through a sequence of frames.</p>
<p class="notice">Offline fallback: these are recorded dataset examples and stored model outputs, not live inference. No server or internet is needed. Prepared 13 October 2026.</p>
<section><h2>From frames to a prediction</h2><p>8 ordered frames → subtract first frame → ResNet18 → GRU → 9 expression scores.</p><p>The live app also displays independent brow/mouth flow and tests sensitivity by replacing individual frames. Neither is proof of the model's causal reasoning.</p></section>'''
    document+=''.join(cards)
    document+=f'<section><h2>What the local audit revealed</h2><table><tr><th>Actor folder</th><th>Sequences</th><th>Label matches</th><th>Macro F1</th></tr>{table}</table><p class="notice">77.3% overall includes likely training examples. The checkpoint has no training provenance. Emotions5 was the old script’s validation folder, but this is not a certified independent test. Multiple camera views are correlated.</p></section>'
    document+='''<section><h2>What I learned</h2><p>Data-loader names silently excluded examples. A high model score can be wrong. Performance changes sharply between people. A new face-crop experiment did not improve development results. Full sequences can return to neutral after the peak.</p><p>Next questions: better alignment, clearer category definitions, and a controlled static-versus-sequence comparison.</p></section><footer>Stimuli: MPI Small Facial Expression Database, Cunningham and colleagues. Related database reference: Kaulard et al. (2012). Private local demonstration only; do not publish or redistribute the embedded dataset images. <a href="https://www.b-tu.de/en/graphic-systems/databases/the-small-mpi-facial-expression-database">Dataset source</a>.</footer></main></html>'''
    (ROOT/'DEMO_BACKUP.html').write_text(document)
    packages=['torch','torchvision','opencv-python','numpy','Pillow','streamlit','pandas']
    (ROOT/'requirements-current.txt').write_text('\n'.join(f'{p}=={importlib.metadata.version(p)}' for p in packages)+'\n')
    out=ROOT/'dist'; out.mkdir(exist_ok=True)
    files=list(ROOT.glob('*.py'))+list(ROOT.glob('*.md'))+list(ROOT.glob('*.command'))+list(ROOT.glob('requirements*.txt'))+[ROOT/'run_demo.sh',ROOT/'.gitignore']
    files+=list((ROOT/'tests').glob('*.py'))+list((ROOT/'.streamlit').glob('*.toml'))+list((ROOT/'reports').glob('*.json'))
    with zipfile.ZipFile(out/'ExpressionInMotion-code.zip','w',zipfile.ZIP_DEFLATED) as z:
        for path in files: z.write(path,'ExpressionInMotion/'+str(path.relative_to(ROOT)))
    with zipfile.ZipFile(out/'ExpressionInMotion-local-runtime.zip','w',zipfile.ZIP_DEFLATED) as z:
        for path in files+[ROOT/'expression_sequence_model.pt']+list((ROOT/'models').glob('*.pt')):
            z.write(path,'ExpressionInMotion/'+str(path.relative_to(ROOT)))
    print('Created DEMO_BACKUP.html and dist/ExpressionInMotion-code.zip')
    print('Code archive excludes weights; local-runtime archive includes both checkpoints. Both exclude datasets, virtual environment and the embedded-image backup. Existing workspace is the complete runnable copy.')
if __name__=='__main__': main()
