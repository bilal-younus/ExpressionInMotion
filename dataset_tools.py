"""Inventory sequences and explicitly record approximate mappings and exclusions."""
import json
from collections import Counter
from expression_core import ROOT,CLASSES,folder_frames
ALIASES={'agree':'agree_continue','thinking_problem':'thinking_memory','confused':'confusion',
 'thinking_considering':'thinking_memory','thinking_problemsolving':'thinking_memory',
 'thinking_problem_solving':'thinking_memory','i_dont_know':'clueless','i_do_not_know':'clueless',
 'i_dont_understand':'clueless','i_do_not_understand':'clueless','impressed':'pleasant_surprise'}
for s in ('considered','pure','reluctant'): ALIASES['agree_'+s]='agree_continue'
for s in ('considered','pure','reluctant'): ALIASES['disagree_'+s]='disagree'
for s in ('achievement','laughing','satiated','schadenfreude'): ALIASES['happy_'+s]='happy'

def normalized(name):
    name=name.lower().replace('-','_')
    return name if name in CLASSES else ALIASES.get(name)

def inventory():
    rows=[]
    for root in sorted(ROOT.glob('Emotions*')):
        if not root.is_dir(): continue
        folders=sorted(root.glob('*/cam*')) if root.name!='Emotions6' else sorted(root.glob('Subset*/*'))
        for folder in folders:
            if not folder.is_dir(): continue
            frames=folder_frames(folder)
            if not frames: continue
            expression=folder.parent.name if root.name!='Emotions6' else folder.name
            label=normalized(expression)
            rows.append({'folder':str(folder.relative_to(ROOT)),'actor':root.name,
              'camera':folder.name if root.name!='Emotions6' else 'unspecified',
              'source_expression':expression,'class':label,'frame_count':len(frames),
              'mapping':'exact' if expression in CLASSES else ('approximate' if label else 'excluded'),
              'reason':None if label else 'No agreed mapping to the nine output categories'})
    return rows

def audit():
    rows=inventory()
    report={'sequences':rows,'total_frames':sum(r['frame_count'] for r in rows),
      'small_sequences':sum(r['actor']!='Emotions6' for r in rows),
      'mapped_by_actor':dict(Counter(r['actor'] for r in rows if r['class'])),
      'mapped_by_class':dict(Counter(r['class'] for r in rows if r['class'])),
      'notes':['Approximate aliases are category choices, not proven semantic equivalence.',
       'Emotions6 is audited separately and excluded from default training/evaluation.',
       'Camera views of one performance are correlated.']}
    path=ROOT/'reports'/'dataset_audit.json'; path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report,indent=2)); return report

if __name__=='__main__':
    print(json.dumps({k:v for k,v in audit().items() if k!='sequences'},indent=2))
