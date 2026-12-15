import os
import subprocess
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


def cloud_ocr(image):
    # Pipe pixels directly to Tesseract without a shared upload directory.
    buffer = BytesIO()
    image.thumbnail((3200, 3200))
    image.save(buffer, format="PNG")
    try:
        result = subprocess.run(
            ["tesseract", "stdin", "stdout", "-l", "kor+eng", "--psm", "6"],
            input=buffer.getvalue(), capture_output=True, timeout=45, check=True,
            env={**os.environ, "OMP_THREAD_LIMIT": "1"},
        )
    except subprocess.TimeoutExpired:
        raise ValueError("글자 읽기 시간이 초과됐습니다. 문서 부분만 잘라 다시 올려 주세요.") from None
    except (OSError, subprocess.CalledProcessError):
        raise ValueError("서버에서 글자를 읽지 못했습니다. 아래에 문서 내용을 직접 입력할 수 있습니다.") from None
    return result.stdout.decode("utf-8").strip()


def read_image(content, *, cloud=False):
    from PIL import Image, ImageOps
    if len(content) > 10 * 1024 * 1024:
        raise ValueError("사진은 10MB 이하로 첨부해 주세요.")
    with Image.open(BytesIO(content)) as image:
        if image.width * image.height > 20_000_000:
            raise ValueError("사진은 2천만 픽셀 이하로 줄여 주세요.")
        rgb = ImageOps.exif_transpose(image).convert("RGB")
    text = cloud_ocr(rgb) if cloud else paddle_ocr(rgb)
    if not text:
        raise ValueError("사진에서 글자를 찾지 못했습니다. 선명한 사진으로 다시 시도해 주세요.")
    return text


def paddle_ocr(image):
    import numpy as np
    pixels = np.array(image)[:, :, ::-1].copy()
    lines = []
    for result in get_engine().predict(pixels):
        lines.extend(result["rec_texts"])
    return "\n".join(lines).strip()
