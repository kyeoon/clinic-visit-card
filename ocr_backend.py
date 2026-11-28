from functools import lru_cache
from io import BytesIO


@lru_cache(maxsize=1)
def get_engine():
    from paddleocr import PaddleOCR
    return PaddleOCR(
        lang="korean", ocr_version="PP-OCRv5", device="cpu",
        # The CPU oneDNN backend cannot convert some PIR model attributes.
        enable_mkldnn=False,
        use_doc_orientation_classify=False, use_doc_unwarping=False,
        use_textline_orientation=False,
    )


def read_image(content):
    import numpy as np
    from PIL import Image, ImageOps
    if len(content) > 10 * 1024 * 1024:
        raise ValueError("사진은 10MB 이하로 첨부해 주세요.")
    with Image.open(BytesIO(content)) as image:
        if image.width * image.height > 20_000_000:
            raise ValueError("사진은 2천만 픽셀 이하로 줄여 주세요.")
        pixels = np.array(ImageOps.exif_transpose(image).convert("RGB"))[:, :, ::-1].copy()
    lines = []
    for result in get_engine().predict(pixels):
        lines.extend(result["rec_texts"])
    text = "\n".join(lines).strip()
    if not text:
        raise ValueError("사진에서 글자를 찾지 못했습니다. 선명한 사진으로 다시 시도해 주세요.")
    return text
