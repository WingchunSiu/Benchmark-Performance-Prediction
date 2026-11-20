"""Scoring and atomic-file helpers retained from the audited mathematics experiment."""
import json, hashlib, re
from pathlib import Path
def write(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def boxed(text):
 for match in reversed(list(re.finditer(r'\\boxed\{',text))):
  start=match.start();d=1;j=match.end()
  while j<len(text) and d:
   if text[j]=='{':d+=1
   elif text[j]=='}':d-=1
   j+=1
  if d==0:return text[start:j]
 return ''
def asks_percentage(problem):
 return bool(re.search(r'\b(?:what|which)\s+(?:percent|percentage)\b|\b(?:what|find|calculate|determine|compute)\s+(?:is\s+)?(?:the\s+)?(?:percent|percentage)\b|\bas\s+a\s+percent(?:age)?\b',problem,re.I))
