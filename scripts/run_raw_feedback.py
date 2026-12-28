"""Run the archive feedback experiment end-to-end. Requires V5 and V6 artifacts."""
from pathlib import Path
import subprocess
import sys


def main():
    root=Path(__file__).resolve().parents[1]
    def run(name):
        subprocess.run([sys.executable,str(root/'scripts'/name)],cwd=root,check=True)
    run('raw_feedback_data.py')
    folder=root/'artifacts/reports/raw_feedback_v7'
    marker=folder/'downloads.done'
    marker.touch()
    try:
        run('process_raw_views.py')
    finally:
        marker.unlink(missing_ok=True)
    run('train_raw_feedback.py')


if __name__=='__main__':
    main()
