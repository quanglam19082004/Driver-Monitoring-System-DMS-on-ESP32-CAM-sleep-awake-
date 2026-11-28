import random
import shutil
from collections import defaultdict
from pathlib import Path

SRC_DIR = Path(r"D:\Chuyen_de_2\archive\data\test")
DST_DIR = Path(r"D:\Chuyen_de_2\test_100_stratified")
CLASSES = ["Awake", "Sleepy"]  # Đổi lại nếu tên thư mục con khác (vd: open eyes / close eyes)
N_PER_CLASS = 50
SEED = 42

def sample_stratified_by_subject(folder: Path, n_samples: int, seed: int = 42):
    rng = random.Random(seed)
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    files = sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in exts
    )

    # 1. Gom toàn bộ ảnh theo mã đối tượng (s0001, s0002, ...)
    groups = defaultdict(list)
    for p in files:
        subject_id = p.stem.split("_")[0]
        groups[subject_id].append(p)

    # 2. Xáo trộn thứ tự đối tượng và ảnh trong từng đối tượng
    subject_ids = sorted(groups.keys())
    rng.shuffle(subject_ids)
    for sid in subject_ids:
        rng.shuffle(groups[sid])

    # 3. Lấy xoay vòng (round-robin) mỗi đối tượng 1 ảnh cho đến khi đủ N
    selected = []
    idx = 0
    while len(selected) < n_samples:
        added = False
        for sid in subject_ids:
            if idx < len(groups[sid]):
                selected.append(groups[sid][idx])
                added = True
                if len(selected) == n_samples:
                    break
        if not added:
            break
        idx += 1

    used_subjects = sorted({p.stem.split("_")[0] for p in selected})
    return selected, used_subjects

if DST_DIR.exists():
    shutil.rmtree(DST_DIR)

all_subjects = set()
for cls in CLASSES:
    src_cls = SRC_DIR / cls
    dst_cls = DST_DIR / cls
    dst_cls.mkdir(parents=True, exist_ok=True)

    picked, subjects = sample_stratified_by_subject(src_cls, N_PER_CLASS, SEED)
    all_subjects.update(subjects)
    for p in picked:
        shutil.copy2(p, dst_cls / p.name)

    print(f"[{cls}] Đã chép {len(picked)} ảnh từ {len(subjects)} đối tượng: {subjects[:5]}...")

print(f"\nTổng cộng: {len(all_subjects)} đối tượng khác nhau -> Lưu tại: {DST_DIR}")