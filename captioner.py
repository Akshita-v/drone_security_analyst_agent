import os
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch
from transformers import BlipForConditionalGeneration, BlipProcessor


class SceneCaptioner:
    def __init__(
        self,
        model_name: str = "Salesforce/blip-image-captioning-base",
        max_new_tokens: int = 35,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.hf_token = os.getenv("HF_TOKEN") or None
        self._processor: BlipProcessor | None = None
        self._model: BlipForConditionalGeneration | None = None
        self.caption_calls = 0

    def _ensure_loaded(self) -> None:
        if self._model is None or self._processor is None:
            load_options = {"token": self.hf_token} if self.hf_token else {}
            self._processor = BlipProcessor.from_pretrained(self.model_name, **load_options)
            model = BlipForConditionalGeneration.from_pretrained(self.model_name, **load_options)
            model.to(self.device)
            model.eval()
            self._model = model

    def caption_bgr_frame(self, frame_bgr: np.ndarray | None) -> str:
        if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
            return ""
        self._ensure_loaded()
        assert self._processor is not None and self._model is not None

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        inputs = self._processor(images=pil_img, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out_ids = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        self.caption_calls += 1
        return self._processor.decode(out_ids[0], skip_special_tokens=True).strip()

    def caption_image_file(self, image_path: str | Path) -> str:
        p = Path(image_path)
        if not p.is_file():
            return ""
        img = cv2.imread(str(p))
        return self.caption_bgr_frame(img)