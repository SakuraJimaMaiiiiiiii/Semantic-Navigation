"""Load the unmodified OpenAI repository without shadowing existing clip users."""
import importlib.util
from pathlib import Path
import sys
import threading
import subprocess


REPOSITORY='https://github.com/openai/CLIP.git'
COMMIT='d05afc436d78f1c48dc0dbf8e5980a9d471f35f6'
SOURCE=Path(__file__).resolve().parents[1]/'.tools/openai_clip'
_NAMESPACE='_semantic_openai_clip'
_IMPORT_LOCK=threading.Lock()


def source_info():
    """Audit provenance against the pinned repository, including local edits."""
    if not (SOURCE/'clip/__init__.py').is_file():
        raise FileNotFoundError('Official CLIP source missing; run python tools/setup_clip_interface.py')
    def git(*args):
        return subprocess.check_output(['git','-C',str(SOURCE),*args],text=True).strip()
    repository=git('config','--get','remote.origin.url')
    commit=git('rev-parse','HEAD')
    unmodified=not git('status','--porcelain','--untracked-files=no')
    return dict(repository=repository,commit=commit,unmodified=unmodified,
                verified=repository==REPOSITORY and commit==COMMIT and unmodified)


def load_official_clip():
    """Return OpenAI's native load/tokenize API; do not load weights here."""
    with _IMPORT_LOCK:
        if _NAMESPACE in sys.modules:return sys.modules[_NAMESPACE]
        entry=SOURCE/'clip/__init__.py'
        if not source_info()['verified']:
            raise RuntimeError('CLIP source must match the pinned, unmodified OpenAI repository')
        spec=importlib.util.spec_from_file_location(_NAMESPACE,entry,
            submodule_search_locations=[str(entry.parent)])
        module=importlib.util.module_from_spec(spec)
        sys.modules[_NAMESPACE]=module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(_NAMESPACE,None)
            raise
        return module
