"""Explicit local-weight video smoke/latency test; no scene, flight or image files."""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np


def synthetic_clip():
    frames = []
    for shift in (0, 4, 8):
        image = np.full((180, 320, 3), 35, np.uint8)
        cv2.rectangle(image, (90+shift, 65), (180+shift, 115), (20, 20, 200), -1)
        cv2.rectangle(image, (110+shift, 55), (160+shift, 85), (50, 50, 80), -1)
        frames.append(image)
    mask = np.zeros((180, 320), np.uint8)
    mask[55:116, 90:181] = 1
    packet = dict(evidence_kind='detection', timestamp=10., image_size=[320, 180],
        candidates=[dict(class_name='car', color='red', color_confidence=.9, confidence=.9,
            box=[90, 55, 181, 116], mapped_identity='synthetic_vehicle',
            mask_grid=cv2.resize(mask, (72, 40), interpolation=cv2.INTER_NEAREST).tolist())])
    return frames, [10., 10.2, 10.4], packet


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default=str(root/'detections/Yolomode/sam3.pt'))
    parser.add_argument('--shared-image', action='store_true')
    args = parser.parse_args()
    import torch
    from exploration_wildos.search_sam3_video import OfficialVideoClips
    from navigation.target import SemanticTargetRequest
    frames, stamps, packet = synthetic_clip()
    # This manually supplied synthetic seed tests the API, never classifier accuracy.
    report = dict(test='synthetic_mask_seed_with_real_weights', weights_tested=False,
                  semantic_accuracy_tested=False, flight_tested=False)
    adapter = engine = None
    try:
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        print('Loading local official SAM3 video weights...', flush=True)
        if args.shared_image:
            from tools.sam3_search_service import SearchSAM3
            engine = SearchSAM3(args.checkpoint)
            adapter = engine.video
        else:
            adapter = OfficialVideoClips.load(args.checkpoint)
        torch.cuda.synchronize()
        report['load_seconds'] = time.perf_counter()-started
        report['weights_tested'] = True
        report['parameter_gib'] = sum(p.numel()*p.element_size() for p in adapter.predictor.model.parameters())/1024**3
        if engine is not None:
            started = time.perf_counter()
            result = engine.predict(frames[0][:, :, ::-1].copy(), ['car', 'column'], .25)
            torch.cuda.synchronize()
            report['shared_image_seconds'] = time.perf_counter()-started
            report['shared_image_masks_shape'] = list(result['masks'].shape)
        timings = []
        for attempt in range(2):
            started = time.perf_counter()
            output = adapter.track_clip(frames, stamps, packet,
                SemanticTargetRequest(class_name='vehicle', color='red'), generation=attempt)
            torch.cuda.synchronize()
            timings.append(time.perf_counter()-started)
            report['frames_returned'] = len(output)
            report['states'] = [p['state'] for p in output]
            if engine is not None:
                # Exercise image -> video -> image on the same learned modules.
                engine.predict(frames[-1][:, :, ::-1].copy(), ['car'], .25)
        report.update(success=True, clip_seconds=timings,
            peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
            peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3)
    except Exception as error:
        report.update(success=False, error=f'{type(error).__name__}: {error}')
        import traceback
        traceback.print_exc()
    finally:
        if adapter is not None:
            adapter.predictor.shutdown()
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0 if report.get('success') else 1


if __name__ == '__main__':
    sys.exit(main())
