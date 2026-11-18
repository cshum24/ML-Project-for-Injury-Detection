"""Display the latest YOLO progress row without storing batch history."""
import time
from pathlib import Path

if __name__ == '__main__':
    path = Path('runs/v1-progress.txt')
    previous = None
    try:
        while True:
            current = path.read_text().strip() if path.exists() else 'Waiting for training progress...'
            if current != previous:
                print('\r\033[2K' + current, end='', flush=True)
                previous = current
            time.sleep(.5)
    except KeyboardInterrupt:
        print()
