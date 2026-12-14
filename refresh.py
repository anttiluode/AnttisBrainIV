"""Refresh the static viewer's dataset using local calibration results."""
from pathlib import Path
import json
root=Path(__file__).parent
page=root/'index.html'
start,old=page.read_text(encoding='utf-8').split('const data=',1)
_,end=old.split('\nconst by=',1)
data=json.loads((root/'calibration.json').read_text())
page.write_text(start+'const data='+json.dumps(data,separators=(',',':')).replace('<','\\u003c')+'\nconst by='+end,encoding='utf-8')
