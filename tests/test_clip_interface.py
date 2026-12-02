"""Official CLIP interface; online search owns its one explicit background adapter."""
from dataclasses import asdict
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vision_language.clip_interface import CLIPInterface


def adapter(tmp_path,monkeypatch):
    checkpoint=tmp_path/'clip.pt';checkpoint.write_bytes(b'fake weights used only by fake backend')
    seen=[]
    def preprocess(image):
        seen.append(np.asarray(image).copy())
        return torch.from_numpy(np.asarray(image).copy()).permute(2,0,1).float()
    class Model:
        def eval(self):return self
        def encode_image(self,images):
            assert torch.is_inference_mode_enabled()
            return images[:,:,0,0].half()
        def encode_text(self,tokens):
            assert torch.is_inference_mode_enabled()
            return tokens.half()
    vectors={'red':[3.,0.,0.],'blue':[0.,0.,4.],'negative red':[-2.,0.,0.],
             'diagonal':[3.,4.,0.]}
    def tokenize(texts,*,truncate):
        assert truncate is False
        if any(len(t)>77 for t in texts):raise RuntimeError('input is too long')
        return torch.tensor([vectors[t] for t in texts])
    backend=NS(load=Mock(return_value=(Model(),preprocess)),tokenize=Mock(side_effect=tokenize))
    monkeypatch.setattr('vision_language.official_clip.load_official_clip',lambda:backend)
    return CLIPInterface(checkpoint),backend,seen


def test_import_and_construction_do_not_import_gpu_stack_or_load_any_model():
    root=Path(__file__).resolve().parents[1]
    script='''
import builtins
original=builtins.__import__
def checked(name,*args,**kwargs):
    if name.split('.')[0] in {'clip','torch','torchvision','PIL','cv2','detections','vehicle'}:
        raise AssertionError('Optional dependency imported: '+name)
    return original(name,*args,**kwargs)
builtins.__import__=checked
from vision_language.clip_interface import CLIPInterface
interface=CLIPInterface()
assert not interface.loaded and interface.device=='cpu'
interface.close()
'''
    result=subprocess.run([sys.executable,'-B','-c',script],cwd=root,capture_output=True,text=True,timeout=15)
    assert result.returncode==0,result.stderr


def test_load_requires_a_real_local_path_and_never_passes_a_model_name_to_clip(tmp_path,monkeypatch):
    interface,backend,_=adapter(tmp_path,monkeypatch)
    assert not interface.loaded
    with pytest.raises(RuntimeError,match='load'):
        interface.encode_image(np.zeros((2,2,3),np.uint8))
    backend.load.assert_not_called()
    assert interface.load() is interface
    backend.load.assert_called_once_with(str(interface.checkpoint),device='cpu',jit=False)
    interface.load();assert backend.load.call_count==1
    interface.close();assert not interface.loaded
    interface.load();assert backend.load.call_count==2
    missing=CLIPInterface(tmp_path/'ViT-B'/'32')
    with pytest.raises(FileNotFoundError):missing.load()
    assert backend.load.call_count==2


def test_bgr_input_becomes_rgb_and_features_are_unit_float32_without_mutating_input(tmp_path,monkeypatch):
    interface,_,seen=adapter(tmp_path,monkeypatch)
    image=np.full((3,4,3),[0,0,200],np.uint8)
    before=image.copy()
    result=interface.load().encode_image(image[:,::2])  # Noncontiguous ROI supported.
    assert seen[0][0,0].tolist()==[200,0,0]
    assert result.shape==(3,) and result.dtype==np.float32
    np.testing.assert_allclose(result,[1.,0.,0.])
    np.testing.assert_array_equal(image,before)
    texts=interface.encode_texts(['diagonal','blue'])
    np.testing.assert_allclose(texts,[[.6,.8,0.],[0.,0.,1.]],atol=1e-6)
    assert texts.dtype==np.float32


def test_cosines_keep_text_order_negative_values_and_do_not_depend_on_other_candidates(tmp_path,monkeypatch):
    interface,_,_=adapter(tmp_path,monkeypatch)
    image=np.full((2,2,3),[0,0,200],np.uint8)
    interface.load()
    result=interface.compare(image,['blue','red','negative red'])
    assert result.texts==('blue','red','negative red')
    assert result.similarities==(0.,1.,-1.)
    assert result.score_type=='cosine_similarity'
    assert interface.compare(image,['blue','red']).similarities==result.similarities[:2]
    assert asdict(result)['similarities']==(0.,1.,-1.)


@pytest.mark.parametrize('image',[np.zeros((4,4),np.uint8),np.zeros((4,4,4),np.uint8),
    np.zeros((0,4,3),np.uint8),np.zeros((4,4,3),np.float32)])
def test_invalid_image_layout_or_range_is_not_silently_converted(tmp_path,monkeypatch,image):
    interface,_,_=adapter(tmp_path,monkeypatch);interface.load()
    with pytest.raises(ValueError,match='BGR image'):interface.encode_image(image)


@pytest.mark.parametrize('texts',[[],[''],['red',None],['  ']])
def test_invalid_text_lists_are_rejected(tmp_path,monkeypatch,texts):
    interface,_,_=adapter(tmp_path,monkeypatch);interface.load()
    with pytest.raises(ValueError):interface.encode_texts(texts)


def test_plain_string_and_overlong_text_are_not_silently_truncated(tmp_path,monkeypatch):
    interface,_,_=adapter(tmp_path,monkeypatch);interface.load()
    with pytest.raises(TypeError):interface.encode_texts('red')
    with pytest.raises(RuntimeError,match='too long'):interface.encode_texts(['r'*78])


@pytest.mark.parametrize('invalid',[torch.zeros((1,3)),torch.tensor([[float('nan'),1.,0.]]),
    torch.tensor([[float('inf'),1.,0.]])])
def test_invalid_encoder_features_are_not_published_as_similarity(tmp_path,monkeypatch,invalid):
    interface,_,_=adapter(tmp_path,monkeypatch);interface.load()
    interface._model.encode_image=lambda _:invalid
    with pytest.raises(ValueError):interface.encode_image(np.zeros((2,2,3),np.uint8))


def test_close_blocks_inference_and_releases_owned_references(tmp_path,monkeypatch):
    interface,_,_=adapter(tmp_path,monkeypatch);interface.load()
    interface.close();interface.close()
    assert not interface.loaded and interface._torch is None
    with pytest.raises(RuntimeError,match='load'):interface.encode_texts(['red'])


def test_only_search_memory_imports_clip_and_original_runtime_stays_isolated():
    import ast
    root=Path(__file__).resolve().parents[1]
    files=[*root.glob('run_*.py')]
    for folder in ('application','exploration_wildos','navigation','mission','detections','vehicle'):
        files.extend((root/folder).glob('*.py'))
    for path in files:
        tree=ast.parse(path.read_text(encoding='utf-8-sig'))
        for node in ast.walk(tree):
            if isinstance(node,ast.Import):names=[a.name for a in node.names]
            elif isinstance(node,ast.ImportFrom):names=[node.module or '']
            else:continue
            if any(n=='vision_language' or n.startswith('vision_language.') for n in names):
                assert path.relative_to(root).as_posix() == 'exploration_wildos/search_clip_memory.py',path
