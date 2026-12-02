"""Pinned OpenAI source is used without replacing the original detector's clip."""
from types import SimpleNamespace as NS
import sys

import pytest

from vision_language import official_clip


def source(tmp_path,monkeypatch,body='def load(): return __name__\ndef tokenize(): return 77\n'):
    package=tmp_path/'clip';package.mkdir()
    (package/'__init__.py').write_text(body,encoding='utf-8')
    monkeypatch.setattr(official_clip,'SOURCE',tmp_path)
    monkeypatch.setattr(official_clip,'_NAMESPACE','_clip_test_official')
    monkeypatch.setattr(official_clip,'source_info',lambda:dict(verified=True))
    monkeypatch.delitem(sys.modules,'_clip_test_official',raising=False)
    return package


def test_official_native_api_is_returned_without_shadowing_global_clip(tmp_path,monkeypatch):
    source(tmp_path,monkeypatch)
    original=NS(origin='existing detector dependency')
    monkeypatch.setitem(sys.modules,'clip',original)
    clip=official_clip.load_official_clip()
    assert clip.load()=='_clip_test_official' and clip.tokenize()==77
    assert clip.load.__module__=='_clip_test_official'
    assert sys.modules['clip'] is original
    assert official_clip.load_official_clip() is clip
    monkeypatch.delitem(sys.modules,'_clip_test_official')


def test_missing_official_source_does_not_fall_back_to_installed_clip(tmp_path,monkeypatch):
    monkeypatch.setattr(official_clip,'SOURCE',tmp_path)
    monkeypatch.setattr(official_clip,'_NAMESPACE','_clip_test_missing')
    monkeypatch.setitem(sys.modules,'clip',NS(load=lambda:None))
    with pytest.raises(FileNotFoundError,match='setup_clip_interface'):
        official_clip.load_official_clip()


def test_unverified_source_is_not_imported(tmp_path,monkeypatch):
    source(tmp_path,monkeypatch,body="raise AssertionError('unverified code executed')\n")
    monkeypatch.setattr(official_clip,'source_info',lambda:dict(verified=False))
    with pytest.raises(RuntimeError,match='unmodified OpenAI'):
        official_clip.load_official_clip()
    assert '_clip_test_official' not in sys.modules


def test_import_failure_can_be_retried_without_a_poisoned_root_module(tmp_path,monkeypatch):
    package=source(tmp_path,monkeypatch,body="raise RuntimeError('missing dependency')\n")
    with pytest.raises(RuntimeError,match='missing dependency'):
        official_clip.load_official_clip()
    assert '_clip_test_official' not in sys.modules
    (package/'__init__.py').write_text('def load(): return 12345\n',encoding='utf-8')
    assert official_clip.load_official_clip().load()==12345
    monkeypatch.delitem(sys.modules,'_clip_test_official')


@pytest.mark.parametrize('change',['none','repository','commit','modified'])
def test_source_audit_rejects_forks_wrong_revisions_and_local_edits(tmp_path,monkeypatch,change):
    package=tmp_path/'clip';package.mkdir();(package/'__init__.py').touch()
    monkeypatch.setattr(official_clip,'SOURCE',tmp_path)
    values=[official_clip.REPOSITORY,official_clip.COMMIT,'']
    if change=='repository':values[0]='https://github.com/ultralytics/CLIP.git'
    if change=='commit':values[1]='different-commit'
    if change=='modified':values[2]=' M clip/model.py'
    calls=[]
    def git(command,**kwargs):
        calls.append(command)
        return values[len(calls)-1]
    monkeypatch.setattr(official_clip.subprocess,'check_output',git)
    assert official_clip.source_info()['verified']==(change=='none')
    # Read the recorded origin, not a machine's optional URL transport rewrite.
    assert calls[0][-3:]==['config','--get','remote.origin.url']
