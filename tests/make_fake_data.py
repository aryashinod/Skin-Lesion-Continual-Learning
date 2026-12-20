"""
Make a tiny fake dataset with the same folder layout as the Kaggle copies
of HAM10000 and ISIC 2019, so the whole pipeline can be checked on a CPU
in a few minutes. Each class gets its own colour so a model can learn it.

    python tests/make_fake_data.py /tmp/fake
"""

import os
import sys

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

ISIC_FOLDERS = {v: k for k, v in config.ISIC_FOLDER_TO_CLASS.items()}
HAM_CODES = {v: k for k, v in config.HAM_TO_CLASS.items()}


def make_image(cls_idx, rng, size=(320, 260)):
    base = np.array([(cls_idx * 37) % 256, (cls_idx * 91) % 256, (cls_idx * 53) % 256], dtype=np.float32)
    img = base + rng.normal(0, 40, (size[1], size[0], 3))
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def main(root, per_class=60):
    rng = np.random.RandomState(0)
    ham_dir = os.path.join(root, "ham")
    isic_dir = os.path.join(root, "isic")
    os.makedirs(os.path.join(ham_dir, "HAM10000_images_part_1"), exist_ok=True)

    meta = []
    counter = 0
    for cls in config.CLASSES:
        cls_idx = config.CLASS_TO_IDX[cls]
        os.makedirs(os.path.join(isic_dir, ISIC_FOLDERS[cls]), exist_ok=True)
        for k in range(per_class):
            image_id = f"ISIC_{counter:07d}"
            counter += 1
            img = make_image(cls_idx, rng)
            in_ham = cls in HAM_CODES and k < per_class // 2
            ham_only = in_ham and k < 3          # a few images only in HAM
            if not ham_only:
                img.save(os.path.join(isic_dir, ISIC_FOLDERS[cls], f"{image_id}.jpg"))
            if in_ham:
                img.save(os.path.join(ham_dir, "HAM10000_images_part_1", f"{image_id}.jpg"))
                # two images per lesion, like the real HAM10000
                meta.append({"lesion_id": f"HAM_{cls}_{k // 2}", "image_id": image_id, "dx": HAM_CODES[cls]})
    pd.DataFrame(meta).to_csv(os.path.join(ham_dir, "HAM10000_metadata.csv"), index=False)
    print(f"Fake data written to {root}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/fake")
