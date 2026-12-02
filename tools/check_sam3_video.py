"""Read-only official SAM3 video API check: no model, download, UE or flight."""
import importlib
import inspect
import json
from pathlib import Path
import sys


def check():
    source = Path(__file__).resolve().parents[1] / '.tools' / 'sam3'
    if source.is_dir() and str(source) not in sys.path:
        sys.path.insert(0, str(source))
    result = dict(python=sys.version.split()[0], source=str(source),
                  imports_ok=False, instance_mask_api=False, instance_only_propagation=False,
                  model_loaded=False, weights_tested=False, latency_tested=False,
                  online_entry_wired=True, live_session_tested=False)
    try:
        builder = importlib.import_module('sam3.model_builder')
        predictor = importlib.import_module('sam3.model.sam3_video_predictor').Sam3VideoPredictor
        model = importlib.import_module('sam3.model.sam3_video_inference').Sam3VideoInferenceWithInstanceInteractivity
        result.update(imports_ok=callable(builder.build_sam3_video_predictor),
                      instance_mask_api=callable(getattr(predictor, 'add_mask', None))
                          and callable(getattr(model, 'add_tracker_new_mask', None)),
                      instance_only_propagation='force_tracker_propagation' in
                          inspect.signature(model.propagate_in_video).parameters)
        result['modules'] = dict(builder=builder.__file__, model=inspect.getfile(model))
    except Exception as error:
        result['error'] = f'{type(error).__name__}: {error}'
        if isinstance(error, ModuleNotFoundError):
            result['missing_dependency'] = error.name
    result['api_ready'] = all(result[k] for k in
        ('imports_ok', 'instance_mask_api', 'instance_only_propagation'))
    return result


if __name__ == '__main__':
    report = check()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    sys.exit(0 if report['api_ready'] else 1)
