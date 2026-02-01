import os, shutil, random

SRC = "animals/animals90"
DST = "data"
SPLIT = 0.8  # 80% train, 20% val

classes = os.listdir(SRC)

for cls in classes:
    cls_path = os.path.join(SRC, cls)
    if not os.path.isdir(cls_path):
        continue

    images = os.listdir(cls_path)
    random.shuffle(images)

    split_idx = int(len(images) * SPLIT)
    train_imgs = images[:split_idx]
    val_imgs = images[split_idx:]

    for phase, items in [("train", train_imgs), ("val", val_imgs)]:
        out_dir = os.path.join(DST, phase, cls)
        os.makedirs(out_dir, exist_ok=True)

        for img in items:
            shutil.copy(
                os.path.join(cls_path, img),
                os.path.join(out_dir, img)
            )

print("✅ All 90 classes prepared")
