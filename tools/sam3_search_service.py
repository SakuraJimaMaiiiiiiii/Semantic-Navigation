"""Search-only image/video service sharing one official SAM3 model on the GPU."""
import argparse
from contextlib import contextmanager
import io
import json
from pathlib import Path
import sys
import threading

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.sam3_service import OfficialSAM3, SAM3HTTPServer, handler_for
from exploration_wildos.search_sam3_video import OfficialVideoClips
from navigation.target import SemanticTargetRequest
from exploration_wildos.search_vehicle_types import VehicleSearchRequest


class InferenceGate:
    """One GPU operation at a time; pending image requests precede video frames."""
    def __init__(self):
        self.condition = threading.Condition()
        self.busy = False
        self.image_waiters = 0

    @contextmanager
    def job(self, *, image):
        with self.condition:
            if image:
                self.image_waiters += 1
            try:
                self.condition.wait_for(lambda: not self.busy and (image or not self.image_waiters))
                self.busy = True
            finally:
                if image:
                    self.image_waiters -= 1
        try:
            yield
        finally:
            with self.condition:
                self.busy = False
                self.condition.notify_all()

    def video(self):
        return self.job(image=False)


class SearchSAM3(OfficialSAM3):
    def __init__(self, checkpoint):
        import torch
        self.video = OfficialVideoClips.load(checkpoint)
        try:
            from sam3.model.sam3_image_processor import Sam3Processor
            self.torch, self.device = torch, 'cuda'
            self.gate = InferenceGate()
            self.video.inference_gate = self.gate.video
            # Sam3ImageOnVideoMultiGPU inherits Sam3Image. The image processor
            # uses the same detector/weights and its own per-image prompt state.
            self.processor = Sam3Processor(self.video.predictor.model.detector, device='cuda')
            from tools.sam3_image_cache import ImageEmbeddingCache
            self.image_cache=ImageEmbeddingCache(self.processor)
            self.metadata = dict(backend='sam3', api='Sam3Processor/image',
                tracking_api='sam3_mask_clip/v1', checkpoint=str(checkpoint), device='cuda',
                torch_version=torch.__version__, precision='bf16_autocast',
                compatibility='pinned_shared_image_video', image_priority=True)
        except BaseException:
            self.video.predictor.shutdown()
            raise

    def predict(self, image, prompts, confidence):
        with self.gate.job(image=True):
            try:
                return super().predict(image, prompts, confidence)
            except BaseException:
                self.image_cache.clear()
                raise
            finally:
                self.image_cache.release_prompts()
                self.metadata['image_embedding_cache']=self.image_cache.report()

    def warmup(self):
        # Compile video kernels before the flight runtime exists. No semantic
        # observations or synthetic target IDs escape into the application.
        from tools.benchmark_sam3_video import synthetic_clip
        images, stamps, packet = synthetic_clip()
        self.predict(images[0][:, :, ::-1].copy(), ['car'], .25)
        self.image_cache.clear()
        self.video.track_clip(images, stamps, packet,
            SemanticTargetRequest(class_name='vehicle', color='red'), generation=0)

    def close(self):
        self.image_cache.clear()
        self.video.predictor.shutdown()


def search_handler_for(engine):
    base = handler_for(engine)
    video_lock = threading.Lock()

    class Handler(base):
        def do_POST(self):
            if self.path != '/track':
                return super().do_POST()
            acquired = False
            try:
                length = int(self.headers.get('Content-Length', 0))
                if not 0 < length <= 8*1024*1024:
                    raise ValueError('Invalid video request size')
                self.connection.settimeout(8.)
                body = self.rfile.read(length)
                if len(body) != length:
                    raise ValueError('Incomplete video request body')
                # Consume the bounded upload before a busy response. Closing
                # with an unread body can produce a TCP reset on Windows and
                # hide the HTTP 503 from a client still transmitting frames.
                acquired = video_lock.acquire(blocking=False)
                if not acquired:
                    self.reply(503, b'', 'application/json', close=True)
                    return
                with np.load(io.BytesIO(body), allow_pickle=False) as payload:
                    images = payload['bgr']
                    metadata = json.loads(str(payload['metadata'].item()))
                if (images.dtype != np.uint8 or images.ndim != 4 or images.shape[-1] != 3
                        or not 2 <= len(images) <= 3 or max(images.shape[1:3]) > 640):
                    raise ValueError('Expected 2..3 uint8 BGR frames <=640 pixels')
                request = VehicleSearchRequest(**metadata['request'])
                output = engine.video.track_clip(list(images), metadata['timestamps'],
                    metadata['packet'], request, generation=metadata['generation'],
                    target_id=metadata.get('target_id'), target_aliases=metadata.get('target_aliases', []))
                self.reply(200, json.dumps(output).encode(), 'application/json')
            except (ValueError, KeyError, TypeError) as error:
                self.reply(400, str(error).encode('utf-8'), 'text/plain', close=True)
            except Exception as error:
                self.reply(500, str(error).encode('utf-8'), 'text/plain', close=True)
            finally:
                if acquired:
                    video_lock.release()
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--port', type=int, required=True)
    args = parser.parse_args()
    engine = SearchSAM3(args.checkpoint)
    try:
        engine.warmup()
        server = SAM3HTTPServer(('127.0.0.1', args.port), search_handler_for(engine))
        try:
            server.serve_forever()
        finally:
            server.server_close()
    finally:
        engine.close()


if __name__ == '__main__':
    main()
