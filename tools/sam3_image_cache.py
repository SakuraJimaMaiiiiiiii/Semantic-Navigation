"""One exact-image embedding for the search-owned image processor, no outputs."""
import hashlib


class ImageEmbeddingCache:
    def __init__(self, processor):
        self.processor=processor
        self.key=self.state=None
        self.encodes=self.hits=0
        encode=processor.set_image
        def set_image(image):
            key=(image.size,image.mode,hashlib.sha256(image.tobytes()).digest())
            if self.state is not None and key==self.key:
                self.hits+=1
                processor.reset_all_prompts(self.state)
                return self.state
            self.clear()
            state=encode(image)
            self.key,self.state=key,state
            self.encodes+=1
            return state
        processor.set_image=set_image

    def release_prompts(self):
        if self.state is not None:self.processor.reset_all_prompts(self.state)

    def clear(self):
        self.key=self.state=None

    def report(self):
        return dict(encoder_calls=self.encodes,reuses=self.hits,retained_images=int(self.state is not None))
