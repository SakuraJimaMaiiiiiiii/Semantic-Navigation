"""Explicit, offline CLIP feature interface, independent of the flight runtime.

Images use the project's uint8 BGR convention. Features are L2-normalized
float32 NumPy arrays. Comparison scores are cosine similarities, not calibrated
probabilities or vehicle identity decisions. Call load() before any inference.
"""
from dataclasses import dataclass, field
from pathlib import Path


DEFAULT_CHECKPOINT=Path(__file__).resolve().parents[1]/'detections/weights/clip/ViT-B-32.pt'


@dataclass(frozen=True)
class CLIPComparison:
    texts: tuple[str, ...]
    similarities: tuple[float, ...]
    score_type: str = field(default='cosine_similarity',init=False)


class CLIPInterface:
    """One explicitly owned model, intended for a single calling worker.

    Construction only records configuration. load() accepts an existing local
    checkpoint, never a model name that could trigger a network download.
    CPU is the default; GPU use requires an explicit device argument.
    """
    def __init__(self, checkpoint=DEFAULT_CHECKPOINT, *, device='cpu'):
        self.checkpoint=Path(checkpoint).expanduser().resolve()
        self.device=device
        self._model=self._preprocess=self._tokenize=self._torch=None

    @property
    def loaded(self):
        return self._model is not None

    def load(self):
        if self.loaded:return self
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f'CLIP local checkpoint not found: {self.checkpoint}')
        from .official_clip import load_official_clip
        clip=load_official_clip()
        import torch
        model,preprocess=clip.load(str(self.checkpoint),device=self.device,jit=False)
        model.eval()
        self._model,self._preprocess,self._tokenize,self._torch=model,preprocess,clip.tokenize,torch
        return self

    def close(self):
        """Release this instance's model; leave other models/GPU caches alone."""
        self._model=self._preprocess=self._tokenize=self._torch=None

    def _require_loaded(self):
        if not self.loaded:raise RuntimeError('Call CLIPInterface.load() before inference')

    def _unit_features(self, values):
        values=values.float()
        if values.ndim!=2 or not self._torch.isfinite(values).all():
            raise ValueError('CLIP returned invalid feature vectors')
        lengths=values.norm(dim=-1,keepdim=True)
        if not (lengths>0).all():raise ValueError('CLIP returned a zero feature vector')
        return (values/lengths).cpu().numpy().copy()

    def encode_image(self, image_bgr):
        """One H×W×3 uint8 BGR image/crop -> one normalized feature vector."""
        self._require_loaded()
        import numpy as np
        from PIL import Image
        image=np.asarray(image_bgr)
        if image.ndim!=3 or image.shape[2]!=3 or not all(image.shape[:2]) or image.dtype!=np.uint8:
            raise ValueError('CLIP expects a nonempty HxWx3 uint8 BGR image')
        rgb=Image.fromarray(image[:,:,::-1].copy())
        with self._torch.inference_mode():
            batch=self._preprocess(rgb).unsqueeze(0).to(self.device)
            return self._unit_features(self._model.encode_image(batch))[0]

    @staticmethod
    def _texts(texts):
        if isinstance(texts,str):raise TypeError('Pass a sequence of texts, not one string')
        texts=tuple(texts)
        if not texts or any(not isinstance(t,str) or not t.strip() for t in texts):
            raise ValueError('CLIP expects at least one nonempty text')
        return texts

    def encode_texts(self, texts):
        """N texts -> N normalized feature vectors; overlong input is rejected."""
        self._require_loaded()
        texts=self._texts(texts)
        with self._torch.inference_mode():
            tokens=self._tokenize(list(texts),truncate=False).to(self.device)
            return self._unit_features(self._model.encode_text(tokens))

    def compare(self, image_bgr, texts):
        """Return unscaled cosine similarities in the supplied text order."""
        texts=self._texts(texts)
        image=self.encode_image(image_bgr)
        text=self.encode_texts(texts)
        similarities=text@image
        return CLIPComparison(texts,tuple(float(v) for v in similarities))
