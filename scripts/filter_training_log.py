"""Keep epoch summaries and diagnostics from YOLO's console stream."""
import os
import re
import sys
from pathlib import Path

progress_path = Path("runs/v1-progress.txt")

ansi = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')
last_epoch = None

def emit(line):
    global last_epoch
    line = ansi.sub('', line).strip()
    if not line:
        return
    if '%' in line or re.match(r'\d+/\d+\s+', line):
        temporary = progress_path.with_suffix('.tmp')
        temporary.write_text(line + '\n')
        temporary.replace(progress_path)
    epoch = re.match(r'(\d+)/\d+\s+', line)
    if epoch:
        if '100%' in line and epoch.group(1) != last_epoch:
            last_epoch = epoch.group(1)
            print(line.split(': 100%')[0], flush=True)
        return
    if '%' in line or 'engine/trainer:' in line or re.match(r'\d+\s+[-\[\d]', line):
        return
    if any(word in line.lower() for word in (
        'warning', 'error', 'exception', 'traceback', 'resum', 'starting training',
        'epochs completed', 'earlystop', 'results saved', 'validating', 'optimizer stripped',
    )) or re.match(r'(all|abrasions|bruises|burns|cuts|diabetic_wounds|laceration|normal|pressure_wounds|ulcer_wounds|venous_wounds)\s+\d', line):
        print(line, flush=True)

if __name__ == '__main__':
    pending = ''
    while True:
        chunk = os.read(sys.stdin.fileno(), 8192)
        if not chunk:
            break
        pending += chunk.decode('utf-8', errors='replace')
        parts = re.split(r'[\r\n]', pending)
        pending = parts.pop()
        for line in parts:
            emit(line)
    emit(pending)
