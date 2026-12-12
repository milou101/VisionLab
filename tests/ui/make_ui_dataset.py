"""Builds ui_dataset.zip: two classes, one exact duplicate, one corrupt file, and hostile (HTML-like) names."""
import zipfile

import cv2
import numpy as np

rng = np.random.default_rng(5)


def img(size=96):
    g = rng.integers(40, 220, (6, 6, 3)).astype(np.uint8)
    im = cv2.resize(g, (size, size), interpolation=cv2.INTER_CUBIC).astype(np.float32) + rng.normal(0, 10, (size, size, 3))
    return np.clip(im, 0, 255).astype(np.uint8)


enc = lambda a: cv2.imencode(".png", a)[1].tobytes()
evil = "dogs<img src=x onerror=window.__pwned=1>"
with zipfile.ZipFile("ui_dataset.zip", "w") as zf:
    first = None
    for cls in ("cats", evil):
        for i in range(14):
            b = enc(img()); first = first or b
            zf.writestr(f"pets/{cls}/img_{i}.png", b)
    zf.writestr("pets/cats/copy_of_first.png", first)
    zf.writestr("pets/cats/broken.png", b"not really an image")
    zf.writestr(f'pets/{evil}/"><script>window.__pwned=2</script>.png', enc(img()))
print("wrote ui_dataset.zip")
