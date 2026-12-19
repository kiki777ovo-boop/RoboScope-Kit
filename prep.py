from pathlib import Path
import re,difflib
root=Path(__file__).resolve().parent
p=root/'xvla_lerobot_policy.py'
src=p.read_text()
dst=''.join(line for line in src.splitlines(True) if 'ThreadPoolExecutor' not in line and 'self._model_thread.shutdown' not in line)
dst,n=re.subn(r'self\._model_thread\.submit\(self\.(\w+), (\w+)\)\.result\(\)',r'self.\1(\2)',dst)
assert n==3 and '_model_thread' not in dst
compile(dst,'direct.py','exec')
(root/'direct.py').write_text(dst)
(root/'direct.diff').write_text(''.join(difflib.unified_diff(src.splitlines(True),dst.splitlines(True),'stock','direct')))
