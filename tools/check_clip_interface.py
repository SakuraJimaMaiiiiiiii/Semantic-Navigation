"""Standalone CLIP audit. --load-model explicitly runs a CPU-only smoke test."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

from vision_language.clip_interface import CLIPInterface, DEFAULT_CHECKPOINT
from vision_language.official_clip import load_official_clip,source_info

VIT_B32_SHA256='40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'


def check(checkpoint=DEFAULT_CHECKPOINT, *, load_model=False):
    checkpoint=Path(checkpoint).expanduser().resolve()
    report=dict(checkpoint=str(checkpoint),checkpoint_exists=checkpoint.is_file(),
        dependencies_ready=False,api_ready=False,model_loaded=False,inference_tested=False,
        online_entry_wired=True,online_scope='run_wildos_search_only',device='cpu')
    interface=None
    try:
        report['clip_source']=source_info()
        report['official_source_verified']=report['clip_source']['verified']
        clip=load_official_clip()
        report['dependencies_ready']=True
        report['clip_module']=clip.__file__
        report['api_ready']=all(callable(getattr(clip,k,None)) for k in ('load','tokenize'))
        if checkpoint.is_file():
            digest=hashlib.sha256()
            with checkpoint.open('rb') as stream:
                for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
            report['checkpoint_sha256']=digest.hexdigest()
            report['official_vit_b32_checksum_matches']=digest.hexdigest()==VIT_B32_SHA256
        if load_model:
            import numpy as np
            started=time.monotonic()
            interface=CLIPInterface(checkpoint,device='cpu').load()
            report.update(model_loaded=True,load_seconds=time.monotonic()-started)
            # Synthetic input verifies transport/encoding, not car recognition.
            image=np.full((224,224,3),[0,0,200],np.uint8)
            started=time.monotonic()
            result=interface.compare(image,['a red square','a blue square'])
            report.update(inference_tested=True,inference_seconds=time.monotonic()-started,
                          synthetic_comparison=asdict(result),semantic_accuracy_tested=False)
    except Exception as error:
        report['error']=f'{type(error).__name__}: {error}'
    finally:
        if interface is not None:interface.close()
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,default=DEFAULT_CHECKPOINT)
    parser.add_argument('--load-model',action='store_true',help='Explicitly load on CPU and encode synthetic input')
    args=parser.parse_args()
    report=check(args.checkpoint,load_model=args.load_model)
    print(json.dumps(report,indent=2,ensure_ascii=False))
    sys.exit(0 if report['api_ready'] and report['checkpoint_exists'] and 'error' not in report else 1)
