"""Stop a specific YOLO process only after a resumable epoch checkpoint is saved."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pid', type=int, required=True)
    parser.add_argument('--epoch', type=int, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    run = root/'runs/v1'
    log = run/'training.log'
    def event(message):
        with log.open('a') as stream:
            stream.write(f'\n[PAUSE CONTROL] {message}\n')
    command = subprocess.check_output(['ps', '-p', str(args.pid), '-o', 'command='], text=True)
    if '.venv/bin/yolo detect train ' not in command or 'runs/v1/weights/' not in command:
        raise RuntimeError('PID is not the intended baseline training job')
    identity = subprocess.check_output(['ps', '-p', str(args.pid), '-o', 'lstart='], text=True)
    def checkpoint(path):
        data = path.read_bytes()
        return data, torch.load(io.BytesIO(data), map_location='cpu', weights_only=False)
    event(f'Armed: stop after completed epoch {args.epoch}; PID {args.pid}.')
    previous = None
    while True:
        # Detect exit or PID reuse rather than acting on an unrelated process.
        current = subprocess.run(['ps', '-p', str(args.pid), '-o', 'lstart='], capture_output=True, text=True)
        if current.returncode or current.stdout != identity:
            event('Training exited before the requested stop; existing checkpoints were left untouched.')
            return
        try:
            stamp = (run/'weights/last.pt').stat().st_mtime_ns
            if stamp == previous:
                time.sleep(1)
                continue
            data, ckpt = checkpoint(run/'weights/last.pt')
        except (OSError, EOFError, RuntimeError):
            time.sleep(.5)
            continue
        epoch = ckpt['epoch'] + 1
        if epoch < args.epoch:
            previous = stamp
            time.sleep(1)
            continue
        if not ckpt.get('optimizer') or ckpt.get('ema') is None:
            raise RuntimeError('Checkpoint lacks resume state; training left running')
        if ckpt['best_fitness'] == ckpt['train_metrics']['fitness']:
            try:
                _, best = checkpoint(run/'weights/best.pt')
                if best['epoch'] != ckpt['epoch']:
                    time.sleep(.25)
                    continue
            except (OSError, EOFError, RuntimeError):
                time.sleep(.25)
                continue
        os.kill(args.pid, signal.SIGSTOP)
        try:
            data, ckpt = checkpoint(run/'weights/last.pt')
            epoch = ckpt['epoch'] + 1
            assert epoch >= args.epoch and ckpt.get('optimizer')
            temp = run/'weights/resume.tmp'
            with temp.open('wb') as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            saved, verified = checkpoint(temp)
            assert saved == data and verified['epoch'] == ckpt['epoch']
            temp.replace(run/'weights/resume.pt')
            rows = list(csv.DictReader((run/'results.csv').open()))
            assert int(rows[-1]['epoch']) == epoch
            (root/'reports/baseline_metrics.csv').write_bytes((run/'results.csv').read_bytes())
            report = dict(status='paused', requested_epoch=args.epoch, completed_epochs=epoch,
                          next_epoch=epoch+1, checkpoint='runs/v1/weights/resume.pt',
                          sha256=hashlib.sha256(data).hexdigest(), optimizer_state_preserved=True,
                          original_epoch_target=ckpt['train_args']['epochs'], metrics=ckpt['train_metrics'])
            (root/'reports/training_pause.json').write_text(json.dumps(report, indent=2)+'\n')
            meta = root/'reports/baseline_training.json'
            status = json.loads(meta.read_text())
            status.update(status='paused', completed_epochs=epoch, resume_checkpoint=report['checkpoint'],
                          log='runs/v1/training.log', environment='runs/v1/environment.txt',
                          status_note=f'Paused after epoch {epoch}; next epoch {epoch+1}.')
            meta.write_text(json.dumps(status, indent=2)+'\n')
            event(json.dumps(report))
            os.kill(args.pid, signal.SIGTERM)
            os.kill(args.pid, signal.SIGCONT)
        except BaseException:
            os.kill(args.pid, signal.SIGCONT)
            raise
        for old in (run/'weights').glob('epoch*-resume.pt'):
            old.unlink()  # superseded only after verified resume.pt exists and training is stopped
        event(f'Training stopped. Resume from weights/resume.pt at epoch {epoch+1}.')
        return


if __name__ == '__main__':
    main()
