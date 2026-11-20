"""Retrieve aggregate results and run the pre-specified CPU follow-up."""
import json,time,subprocess,sys
from pathlib import Path
import modal

local=Path(__file__).resolve().parent
volume=modal.Volume.from_name('cs467-public-outcomes-20261023')
cloud='/cs467-math-swe-idbd-20261030-v1'
deadline=time.monotonic()+6*3600
while time.monotonic()<deadline:
 try:
  payload=b''.join(volume.read_file(cloud+'/fit.json'))
  result=json.loads(payload)
  assert 'swe' in result and 'paired_math_comparisons' in result
  (local/'fit.json').write_bytes(payload)
  print('Main fit completed; starting the prespecified joint comparison.',flush=True)
  break
 except (FileNotFoundError,modal.exception.NotFoundError):time.sleep(30)
else:raise TimeoutError('No completed fit.json within six hours')

for stage in ['joint_tuned','verify_results']:
 with (local/(stage+'.log')).open('w') as out:
  subprocess.run([sys.executable,'-m','modal','run','--detach',str(local/'remote_cpu.py'),'--stage',stage],stdout=out,stderr=subprocess.STDOUT,check=True)
 print(stage+' completed',flush=True)
for name in ['grading.json','manifest.json']:
 (local/name).write_bytes(b''.join(volume.read_file(cloud+'/'+name)))
print('Aggregate reports downloaded; raw data remain on Modal.',flush=True)
subprocess.run([sys.executable,str(local/'build_report.py')],check=True)
