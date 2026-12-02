"""Fetch pinned, unmodified OpenAI CLIP source; no pip changes or weight download."""
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

from vision_language.official_clip import REPOSITORY,COMMIT,SOURCE,source_info


def git(*args):
    return subprocess.check_output(['git','-C',str(SOURCE),*args],text=True).strip()


def main():
    if not SOURCE.exists():
        subprocess.run(['git','clone','--depth','1',REPOSITORY,str(SOURCE)],check=True)
        if git('rev-parse','HEAD')!=COMMIT:
            subprocess.run(['git','-C',str(SOURCE),'fetch','--depth','1','origin',COMMIT],check=True)
        subprocess.run(['git','-C',str(SOURCE),'checkout','--detach',COMMIT],check=True)
    info=source_info()
    if info['repository']!=REPOSITORY or info['commit']!=COMMIT:
        raise RuntimeError('Existing CLIP source is not the pinned OpenAI version; no files changed')
    if not info['unmodified']:
        raise RuntimeError('Official CLIP tracked files have local modifications; no files changed')
    print(f'Unmodified official CLIP source ready: {SOURCE}')
    print(f'Upstream commit: {COMMIT}')


if __name__=='__main__':main()
