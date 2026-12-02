from pathlib import Path
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from exploration_wildos.search_terminal import parse_target, read_target, prepare_search_target


@pytest.mark.parametrize('text,category,color', [
    ('vehicle','vehicle',None), ('red vehicle','vehicle','red'),
    ('vehicle red','vehicle','red'), ('红色车辆','vehicle','red'),
    ('车辆','vehicle',None), ('灭火器','fire extinguisher',None),
    ('fire extinguisher','fire extinguisher',None)])
def test_terminal_target(text,category,color):
    request=parse_target(text)
    assert request.class_name==category and request.color==color


def test_instance_and_cancel():
    assert parse_target('vehicle_03').instance_id=='vehicle_03'
    assert parse_target('quit') is None
    assert parse_target('退出') is None


@pytest.mark.parametrize('text',['','something','red blue vehicle','red column'])
def test_invalid_input(text):
    with pytest.raises(ValueError):
        parse_target(text)


def test_invalid_input_and_help_allow_retry():
    lines=iter(['help','','red blue vehicle','红色车辆'])
    output=[]
    request=read_target(reader=lambda prompt:next(lines),writer=output.append)
    assert request.color=='red' and request.class_name=='vehicle'
    assert len(output)>=5


def test_eof_cancels():
    def reader(prompt):
        raise EOFError
    assert read_target(reader=reader,writer=lambda text:None) is None


def test_help_entry_has_no_scene_or_sdk_side_effects():
    root=Path(__file__).resolve().parents[1]
    env={**os.environ,'PYTHONUTF8':'1','PYTHONDONTWRITEBYTECODE':'1'}
    result=subprocess.run([sys.executable,'run_wildos_search.py','--help'],cwd=root,
        capture_output=True,text=True,encoding='utf-8',env=env,timeout=20)
    assert result.returncode==0, result.stderr
    assert 'usage:' in result.stdout
    assert 'WebSocket' not in result.stdout
    assert 'Traceback' not in result.stderr


def test_scene_sent_once_before_input_even_with_invalid_input():
    events=[]
    lines=iter(['invalid', 'red vehicle'])
    sender=Mock()
    sender.send_when_ue_ready.side_effect=lambda:events.append('scene_ack')
    def reader(prompt):
        events.append('input')
        return next(lines)
    args=SimpleNamespace(target_request=None)
    assert prepare_search_target(args,sender=sender,reader=reader,writer=lambda text:None)
    assert args.target_request.color=='red'
    assert events==['scene_ack','input','input']
    sender.send_when_ue_ready.assert_called_once_with()


def test_explicit_target_still_sends_scene_without_prompt():
    args=SimpleNamespace(target_request=parse_target('blue vehicle'))
    sender,reader=Mock(),Mock(side_effect=AssertionError('unexpected prompt'))
    assert prepare_search_target(args,sender=sender,reader=reader,writer=lambda text:None)
    sender.send_when_ue_ready.assert_called_once_with()
    reader.assert_not_called()


@pytest.mark.parametrize('outcome',['cancel','scene_failure','target'])
def test_main_reserves_port_then_scene_then_input_then_runtime(monkeypatch,outcome):
    # SDK stubs used by the existing offline explorer integration tests.
    import test_wildos_live_explore  # noqa: F401 -- installs offline SDK stubs
    from exploration_wildos import search_explore as search
    from exploration_wildos import session_service
    events=[]
    server=Mock()
    server.close.side_effect=lambda:events.append('close')
    def reserve(*args):
        events.append('reserve')
        return server
    monkeypatch.setattr(session_service,'WildOSSessionServer',reserve)
    config,args=search.parse_config([],include_perception=True)
    monkeypatch.setattr(search,'_CLI',(config,args))
    sender=Mock()
    def send():
        events.append('scene')
        if outcome=='scene_failure':
            raise RuntimeError('scene failed')
    sender.send_when_ue_ready.side_effect=send
    def reader(prompt):
        events.append('input')
        return 'quit' if outcome=='cancel' else 'red vehicle'
    monkeypatch.setattr('builtins.input',reader)
    def create_runtime(**kwargs):
        events.append('runtime')
        assert args.target_request.color=='red'
        raise RuntimeError('runtime boundary')
    monkeypatch.setitem(sys.modules,'application',SimpleNamespace(
        WebSocketRequestSender=lambda:sender,DemoRuntime=create_runtime))
    service=Mock()
    service.start.side_effect=lambda:events.append('sam3')
    monkeypatch.setitem(sys.modules,'exploration_wildos.search_sam3_process',SimpleNamespace(
        SearchSAM3ServiceProcess=lambda url:service))
    if outcome=='cancel':
        search.main()
        assert events==['reserve','scene','input','close']
        service.start.assert_not_called()
    elif outcome=='scene_failure':
        with pytest.raises(RuntimeError,match='scene failed'):
            search.main()
        assert events==['reserve','scene','close']
        service.start.assert_not_called()
    else:
        with pytest.raises(RuntimeError,match='runtime boundary'):
            search.main()
        assert events==['reserve','scene','input','sam3','runtime','close']
        service.close.assert_called_once_with()
    sender.send_when_ue_ready.assert_called_once_with()


def test_busy_control_port_prevents_scene_send_and_input(monkeypatch):
    import test_wildos_live_explore  # noqa: F401 -- installs offline SDK stubs
    from exploration_wildos import search_explore as search
    from exploration_wildos import session_service
    config,args=search.parse_config([],include_perception=True)
    monkeypatch.setattr(search,'_CLI',(config,args))
    monkeypatch.setattr(session_service,'WildOSSessionServer',Mock(side_effect=OSError('busy')))
    prepare=Mock(side_effect=AssertionError('scene sent without ownership'))
    monkeypatch.setattr('exploration_wildos.search_terminal.prepare_search_target',prepare)
    with pytest.raises(OSError,match='busy'):
        search.main()
    prepare.assert_not_called()
