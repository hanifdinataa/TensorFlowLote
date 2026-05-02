#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════╗
║         SMARTSNACK EC2 — COMPLETE TRAINING SCRIPT v6            ║
║  Jalankan di AWS EC2 Ubuntu setelah git clone foto produk       ║
║                                                                  ║
║  Cara pakai:                                                     ║
║    python3 smartsnack_ec2.py                                     ║
║  atau edit bagian CONFIG di bawah sebelum dijalankan            ║
╚══════════════════════════════════════════════════════════════════╝
"""

import os, re, sys, json, shutil, random
from pathlib import Path
from collections import Counter, defaultdict

# ════════════════════════════════════════════════════════════════════
# KONFIGURASI — EDIT BAGIAN INI SESUAI KONDISI KAMU
# ════════════════════════════════════════════════════════════════════

# Path ke folder product-images
# Karena script dan product-images ada di repo yang sama,
# cukup pakai path relatif dari lokasi script ini
SCRIPT_DIR         = Path(__file__).parent.resolve()
PRODUCT_IMAGES_DIR = SCRIPT_DIR / "product-images"

# Folder output (otomatis dibuat, di luar repo agar tidak ke-push)
OUTPUT_DIR    = SCRIPT_DIR / "smartsnack_output"
ORGANIZED_DIR = OUTPUT_DIR / "organized"
ARTIFACTS_DIR = OUTPUT_DIR / "artifacts"

# ── Hyperparameter ──
IMG_SIZE        = 224
BATCH_SIZE      = 8    # t2.micro RAM 1GB → batch kecil
EPOCHS_PHASE1   = 15
EPOCHS_PHASE2   = 10
LR_PHASE1       = 2e-4
LR_PHASE2       = 3e-6
DROPOUT_RATE    = 0.55
LABEL_SMOOTHING = 0.15
FINE_TUNE_FROM  = 100
N_AUG_TRAIN     = 20   # dikurangi dari 50 agar hemat RAM
N_AUG_VAL       = 5    # dikurangi dari 10

# ════════════════════════════════════════════════════════════════════
# VALIDASI PATH — cek dulu sebelum import tensorflow (lebih cepat)
# ════════════════════════════════════════════════════════════════════

print("=" * 65)
print("  SMARTSNACK EC2 TRAINING PIPELINE v6")
print("=" * 65)

# Auto-detect product-images kalau path di atas salah
def find_product_images() -> Path:
    candidates = [
        PRODUCT_IMAGES_DIR,                        # default: di sebelah script
        SCRIPT_DIR / "product-images",             # sama, eksplisit
        Path.home() / "product-images",            # fallback lama
    ]
    # Cari juga di semua subfolder dari SCRIPT_DIR
    for p in SCRIPT_DIR.rglob("product-images"):
        if p.is_dir():
            candidates.append(p)
    for c in candidates:
        if c.is_dir() and ((c / "drink").exists() or (c / "food").exists()):
            return c
    return None

detected = find_product_images()
if detected is None:
    print("\n❌ FOLDER product-images TIDAK DITEMUKAN!")
    print(f"\nScript ada di: {SCRIPT_DIR}")
    print("\nPastikan struktur repo kamu:")
    print("  nama-repo/")
    print("  ├── smartsnack_ec2.py   ← script ini")
    print("  └── product-images/")
    print("      ├── drink/")
    print("      └── food/")
    sys.exit(1)

PRODUCT_IMAGES_DIR = detected
print(f"\n✅ Folder ditemukan: {PRODUCT_IMAGES_DIR}")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
print(f"✅ Output dir     : {OUTPUT_DIR}")

# ════════════════════════════════════════════════════════════════════
# IMPORT (setelah validasi supaya error lebih cepat ketahuan)
# ════════════════════════════════════════════════════════════════════
print("\n📦 Loading libraries...")

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageDraw, ImageTransform

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks

AUTOTUNE = tf.data.AUTOTUNE

print(f"✅ TensorFlow {tf.__version__}")
gpus = tf.config.list_physical_devices('GPU')
print(f"✅ GPU available : {gpus if gpus else 'TIDAK ADA — pakai CPU (lebih lambat)'}")
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

# ════════════════════════════════════════════════════════════════════
# STEP 1 — FUNGSI AUGMENTASI
# ════════════════════════════════════════════════════════════════════

def sanitize(name: str) -> str:
    """Bersihkan nama kelas jadi aman untuk nama folder."""
    return re.sub(r'[<>:"/\\|?*]', '_', name).strip()

def extract_product_name(filename: str) -> str:
    """Ekstrak nama produk dari nama file."""
    name = Path(filename).stem
    if name.upper().startswith('IMG_') or name.upper().startswith('IMG'):
        return ''
    name = re.sub(r'^\d+_', '', name)
    return name.replace('_', ' ').strip()

def augment_train(img: Image.Image, seed: int) -> Image.Image:
    """
    Augmentasi AGRESIF untuk training.
    Mensimulasikan kondisi nyata: tangan bergerak, sudut miring, cahaya beda.
    """
    rng = random.Random(seed)
    w, h = img.size

    # 1. Flip horizontal (50%)
    if rng.random() > 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)

    # 2. Rotasi agresif ± 45°
    angle = rng.uniform(-45, 45)
    img = img.rotate(angle, fillcolor=(128, 128, 128), expand=False)

    # 3. Brightness ekstrim (simulasi pencahayaan beda)
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.4, 1.8))

    # 4. Contrast
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.6, 1.5))

    # 5. Saturation
    img = ImageEnhance.Color(img).enhance(rng.uniform(0.5, 1.6))

    # 6. Sharpness
    img = ImageEnhance.Sharpness(img).enhance(rng.uniform(0.3, 2.5))

    # 7. Random crop agresif (simulasi zoom/jarak kamera)
    crop = rng.uniform(0.65, 1.0)
    nw = max(int(w * crop), 32)
    nh = max(int(h * crop), 32)
    left = rng.randint(0, max(0, w - nw))
    top  = rng.randint(0, max(0, h - nh))
    img  = img.crop((left, top, left + nw, top + nh)).resize((w, h), Image.LANCZOS)

    # 8. Blur (simulasi motion blur / defocus)
    if rng.random() > 0.4:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.5, 3.0)))

    # 9. Noise
    if rng.random() > 0.5:
        arr = np.array(img, dtype=np.int16)
        arr += np.random.randint(-25, 25, arr.shape, dtype=np.int16)
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)

    # 10. Cutout (blok hitam random — simulasi jari/tangan nutup sebagian)
    if rng.random() > 0.5:
        draw = ImageDraw.Draw(img)
        cut_w = rng.randint(w // 8, w // 3)
        cut_h = rng.randint(h // 8, h // 3)
        cx = rng.randint(0, max(0, w - cut_w))
        cy = rng.randint(0, max(0, h - cut_h))
        draw.rectangle([cx, cy, cx + cut_w, cy + cut_h], fill=(128, 128, 128))

    # 11. Perspective skew (simulasi foto miring/tidak frontal)
    if rng.random() > 0.5:
        skew_x = rng.uniform(-0.15, 0.15)
        skew_y = rng.uniform(-0.15, 0.15)
        coeffs = (1, skew_x, -skew_x * h / 2,
                  skew_y, 1, -skew_y * w / 2)
        img = img.transform((w, h), ImageTransform.AffineTransform(coeffs),
                             resample=Image.BILINEAR, fillcolor=(128, 128, 128))
    return img


def augment_val(img: Image.Image, seed: int) -> Image.Image:
    """
    Augmentasi untuk VALIDATION — lebih ringan tapi tetap berubah.
    Val set harus BERBEDA dari training agar akurasi realistis.
    Target val acc: 70-85%.
    """
    rng = random.Random(seed)
    w, h = img.size

    angle = rng.uniform(-30, 30)
    img = img.rotate(angle, fillcolor=(128, 128, 128), expand=False)
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.6, 1.5))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.7, 1.3))

    crop = rng.uniform(0.75, 1.0)
    nw = max(int(w * crop), 32)
    nh = max(int(h * crop), 32)
    left = rng.randint(0, max(0, w - nw))
    top  = rng.randint(0, max(0, h - nh))
    img  = img.crop((left, top, left + nw, top + nh)).resize((w, h), Image.LANCZOS)

    if rng.random() > 0.6:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.5, 1.5)))
    return img

# ════════════════════════════════════════════════════════════════════
# STEP 2 — ORGANIZE DATASET
# ════════════════════════════════════════════════════════════════════

def organize_dataset(product_images_dir: Path, output_dir: Path):
    print('\n' + '=' * 65)
    print('  STEP 2: ORGANIZING DATASET')
    print('=' * 65)

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)
    train_dir = output_dir / 'train'
    val_dir   = output_dir / 'val'
    train_dir.mkdir()
    val_dir.mkdir()

    # Baca semua file per produk
    raw_mapping = {}
    for category in ('food', 'drink'):
        cat_dir = product_images_dir / category
        if not cat_dir.exists():
            print(f'  [WARN] tidak ada folder: {cat_dir}')
            continue
        current_product = None
        for f in sorted(cat_dir.iterdir()):
            if f.suffix.lower() not in ('.jpg', '.jpeg', '.png', '.bmp', '.webp'):
                continue
            name = extract_product_name(f.name)
            if name:
                current_product = name
                raw_mapping.setdefault(current_product, {'category': category, 'images': []})
                raw_mapping[current_product]['images'].append(str(f))
            elif current_product:
                raw_mapping[current_product]['images'].append(str(f))

    if not raw_mapping:
        print("\n❌ Tidak ada produk terdeteksi di product-images!")
        print("Pastikan nama file foto = nama produk (contoh: Aqua.jpg, Sprite.jpg)")
        sys.exit(1)

    print(f'  ✅ {len(raw_mapping)} kelas produk ditemukan')

    # Build safe folder names
    safe_count     = Counter(sanitize(n) for n in raw_mapping.keys())
    collisions     = {s for s, c in safe_count.items() if c > 1}
    name_to_safe   = {}
    safe_to_original = {}
    suffix_counter = defaultdict(int)

    for orig in sorted(raw_mapping.keys()):
        base = sanitize(orig)
        if base in collisions:
            idx = suffix_counter[base]; suffix_counter[base] += 1
            final_safe = f'{base}_{idx}'
        else:
            final_safe = base
        name_to_safe[orig] = final_safe
        safe_to_original[final_safe] = orig

    # Augmentasi dan simpan
    mapping = {}
    total_train = total_val = 0

    for orig_name, info in raw_mapping.items():
        safe  = name_to_safe[orig_name]
        imgs  = info['images']
        n_orig = len(imgs)

        tr_dir = train_dir / safe
        vl_dir = val_dir   / safe
        tr_dir.mkdir(parents=True, exist_ok=True)
        vl_dir.mkdir(parents=True, exist_ok=True)

        # Simpan gambar asli ke train
        orig_imgs_ok = []
        for idx, src in enumerate(imgs):
            dst = tr_dir / f'orig_{idx:04d}.jpg'
            try:
                Image.open(src).convert('RGB').save(str(dst), 'JPEG', quality=95)
                orig_imgs_ok.append(dst)
            except Exception as e:
                print(f'  [WARN] skip {Path(src).name}: {e}')

        if not orig_imgs_ok:
            shutil.rmtree(tr_dir, ignore_errors=True)
            shutil.rmtree(vl_dir, ignore_errors=True)
            continue

        # TRAINING: N_AUG_TRAIN augmentasi agresif per kelas
        for ai in range(N_AUG_TRAIN):
            src_img_path = orig_imgs_ok[ai % n_orig]
            try:
                img = Image.open(src_img_path).convert('RGB')
                aug = augment_train(img, seed=ai * 97 + hash(orig_name) % 100000)
                aug.save(str(tr_dir / f'aug_{ai:04d}.jpg'), 'JPEG', quality=88)
            except Exception as e:
                print(f'  [WARN] train aug gagal {safe} ai={ai}: {e}')

        # VALIDATION: N_AUG_VAL augmentasi SEDANG — seed berbeda!
        for vi in range(N_AUG_VAL):
            src_img_path = orig_imgs_ok[vi % n_orig]
            try:
                img = Image.open(src_img_path).convert('RGB')
                aug = augment_val(img, seed=vi * 113 + hash(orig_name) % 100000 + 999999)
                aug.save(str(vl_dir / f'val_{vi:04d}.jpg'), 'JPEG', quality=90)
            except Exception as e:
                print(f'  [WARN] val aug gagal {safe} vi={vi}: {e}')

        mapping[safe] = {
            'name'    : orig_name,
            'category': info['category'],
            'images'  : imgs,
        }
        total_train += len(list(tr_dir.glob('*.jpg')))
        total_val   += len(list(vl_dir.glob('*.jpg')))

    print(f'  ✅ Kelas        : {len(mapping)}')
    print(f'  ✅ Train images : {total_train}')
    print(f'  ✅ Val images   : {total_val}')
    return mapping, safe_to_original


# ════════════════════════════════════════════════════════════════════
# STEP 3 — BUILD tf.data PIPELINE
# ════════════════════════════════════════════════════════════════════

def build_dataset(organized_dir: Path, class_names: list, split: str):
    img_paths, labels = [], []
    split_dir = organized_dir / split
    for idx, cls in enumerate(class_names):
        cls_dir = split_dir / cls
        if not cls_dir.exists():
            continue
        for f in cls_dir.glob('*.jpg'):
            img_paths.append(str(f))
            labels.append(idx)

    n_classes = len(class_names)

    def load_and_preprocess(path, label):
        raw = tf.io.read_file(path)
        img = tf.image.decode_jpeg(raw, channels=3)
        img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
        img = tf.cast(img, tf.float32) / 127.5 - 1.0          # → [-1, 1]
        lbl = tf.one_hot(label, n_classes)
        return img, lbl

    ds = tf.data.Dataset.from_tensor_slices((img_paths, labels))
    if split == 'train':
        ds = ds.shuffle(len(img_paths), seed=42)
    ds = ds.map(load_and_preprocess, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)
    return ds, len(img_paths)


# ════════════════════════════════════════════════════════════════════
# STEP 4 — BUILD MODEL (MobileNetV2 + custom head)
# ════════════════════════════════════════════════════════════════════

def build_model(num_classes: int) -> keras.Model:
    print('\n' + '=' * 65)
    print('  STEP 4: BUILDING MODEL')
    print('=' * 65)

    # Augmentasi online (hanya saat training, otomatis dinonaktifkan saat inference)
    aug = keras.Sequential([
        layers.RandomFlip('horizontal'),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
    ], name='online_aug')

    base = keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights='imagenet'
    )
    base.trainable = False

    inp = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = aug(inp)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(DROPOUT_RATE)(x)
    x = layers.Dense(256, activation='relu',
                     kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.Dropout(DROPOUT_RATE * 0.7)(x)
    out = layers.Dense(num_classes, activation='softmax',
                       dtype='float32')(x)

    model = keras.Model(inp, out)
    model.compile(
        optimizer=keras.optimizers.Adam(LR_PHASE1),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
        metrics=['accuracy'],
    )
    print(f'  ✅ Model built | Classes: {num_classes}')
    print(f'  ✅ Backbone frozen untuk Phase 1')
    return model


# ════════════════════════════════════════════════════════════════════
# STEP 5 — TRAINING (PHASE 1 + PHASE 2)
# ════════════════════════════════════════════════════════════════════

def compute_class_weights(train_ds, num_classes: int) -> dict:
    label_counts = np.zeros(num_classes)
    for _, lbl_batch in train_ds:
        idxs = np.argmax(lbl_batch.numpy(), axis=1)
        for i in idxs:
            label_counts[i] += 1
    total = label_counts.sum()
    weights = {}
    for i in range(num_classes):
        weights[i] = (total / (num_classes * label_counts[i])) if label_counts[i] > 0 else 1.0
    return weights


def train_model(model, train_ds, val_ds, class_weights: dict):
    print('\n' + '=' * 65)
    print('  STEP 5: TRAINING')
    print('=' * 65)

    checkpoint_path = str(ARTIFACTS_DIR / 'best_model.weights.h5')

    common_callbacks = [
        callbacks.ModelCheckpoint(
            checkpoint_path, monitor='val_accuracy',
            save_best_only=True, save_weights_only=True, verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=4,
            min_lr=1e-7, verbose=1
        ),
        callbacks.EarlyStopping(
            monitor='val_accuracy', patience=8,
            restore_best_weights=True, verbose=1
        ),
        callbacks.TerminateOnNaN(),
    ]

    # ── Phase 1: Frozen backbone ──
    print(f'\n  Phase 1: {EPOCHS_PHASE1} epochs, LR={LR_PHASE1} (backbone frozen)')
    hist1 = model.fit(
        train_ds, validation_data=val_ds,
        epochs=EPOCHS_PHASE1, callbacks=common_callbacks,
        class_weight=class_weights, verbose=1
    )
    best_p1 = max(hist1.history.get('val_accuracy', [0]))
    print(f'\n  ✅ Phase 1 best val_accuracy: {best_p1:.4f}')

    # ── Phase 2: Fine-tune backbone ──
    base_model = [l for l in model.layers if l.name == 'mobilenetv2_1.00_224']
    if base_model:
        base_model[0].trainable = True
        for layer in base_model[0].layers[:FINE_TUNE_FROM]:
            layer.trainable = False
        print(f'  ✅ Fine-tuning dari layer {FINE_TUNE_FROM}+ backbone')

    model.compile(
        optimizer=keras.optimizers.Adam(LR_PHASE2),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
        metrics=['accuracy'],
    )

    print(f'\n  Phase 2: {EPOCHS_PHASE2} epochs, LR={LR_PHASE2} (fine-tuning)')
    hist2 = model.fit(
        train_ds, validation_data=val_ds,
        epochs=EPOCHS_PHASE2, callbacks=common_callbacks,
        class_weight=class_weights, verbose=1
    )
    best_p2 = max(hist2.history.get('val_accuracy', [0]))
    print(f'\n  ✅ Phase 2 best val_accuracy: {best_p2:.4f}')

    final_acc = max(best_p1, best_p2)
    print(f'  ✅ Overall best val_accuracy: {final_acc:.4f}')
    return model, final_acc


# ════════════════════════════════════════════════════════════════════
# STEP 6 — EXPORT TFLITE
# ════════════════════════════════════════════════════════════════════

def export_tflite(model, output_dir: Path, quantize: bool = True) -> Path:
    print('\n' + '=' * 65)
    print('  STEP 6: EXPORT TFLite')
    print('=' * 65)

    # Buat model tanpa aug layer untuk inference
    aug_layers = [l.name for l in model.layers
                  if any(x in l.name.lower() for x in ('random', 'flip', 'rotation', 'zoom'))]
    if aug_layers:
        print(f'  ℹ️  Aug layers dideteksi: {aug_layers} — ini normal, TFLite akan skip saat inference.')

    tflite_path = output_dir / 'smartsnack_model.tflite'

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    if quantize:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
        print('  ✅ Quantization: float16 weights + float32 I/O')

    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,
        tf.lite.OpsSet.SELECT_TF_OPS,
    ]

    tflite_model = converter.convert()
    tflite_path.write_bytes(tflite_model)
    mb = len(tflite_model) / 1024 / 1024
    print(f'  ✅ TFLite saved : {tflite_path} ({mb:.2f} MB)')

    # Verifikasi
    interp = tf.lite.Interpreter(str(tflite_path))
    interp.allocate_tensors()
    inp_d = interp.get_input_details()[0]
    out_d = interp.get_output_details()[0]
    print(f'\n  [VERIFY TFLite]')
    print(f'  Input  shape : {inp_d["shape"]}  dtype: {inp_d["dtype"].__name__}')
    print(f'  Output shape : {out_d["shape"]}  dtype: {out_d["dtype"].__name__}')
    assert inp_d['dtype'] == np.float32, 'Input harus float32!'
    assert list(inp_d['shape']) == [1, IMG_SIZE, IMG_SIZE, 3], 'Input shape salah!'
    print('  ✅ Input float32 [-1, 1] verified — sesuai dengan Flutter')
    return tflite_path


# ════════════════════════════════════════════════════════════════════
# STEP 7 — GENERATE FLUTTER ASSETS
# ════════════════════════════════════════════════════════════════════

def generate_flutter_assets(class_names, safe_to_original, mapping,
                             tflite_path, output_dir, val_accuracy):
    print('\n' + '=' * 65)
    print('  STEP 7: GENERATE FLUTTER ASSETS')
    print('=' * 65)

    output_dir = Path(output_dir)
    label_names = [safe_to_original.get(cn, cn) for cn in class_names]

    # labels.txt
    labels_path = output_dir / 'labels.txt'
    labels_path.write_text('\n'.join(label_names) + '\n', encoding='utf-8')
    print(f'  ✅ labels.txt    : {labels_path} ({len(label_names)} kelas)')

    # metadata.json
    metadata = []
    for idx, cn in enumerate(class_names):
        orig = safe_to_original.get(cn, cn)
        info = mapping.get(cn, {})
        primary = Path(info['images'][0]).name if info.get('images') else ''
        metadata.append({
            'label_index': idx,
            'name'       : orig,
            'category'   : info.get('category', ''),
            'filename'   : primary,
            'image_path' : f'storage/products/{primary}',
        })
    meta_path = output_dir / 'smartsnack_model_metadata.json'
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f'  ✅ metadata.json : {meta_path}')

    mb = tflite_path.stat().st_size / 1024 / 1024
    print(f'\n  {"=" * 50}')
    print(f'  🎉 TRAINING SELESAI!')
    print(f'  {"=" * 50}')
    print(f'  Kelas        : {len(label_names)}')
    print(f'  Val Accuracy : {val_accuracy:.2%}')
    print(f'  Model size   : {mb:.2f} MB')
    print(f'  Input        : ({IMG_SIZE}×{IMG_SIZE}×3) float32 [-1, 1]')
    print(f'  {"=" * 50}')
    print(f'\n  📁 Artifact tersimpan di:')
    print(f'     {output_dir}/')
    print(f'     ├── smartsnack_model.tflite')
    print(f'     ├── labels.txt')
    print(f'     └── smartsnack_model_metadata.json')
    print(f'\n  📥 Download ke laptop lokal dengan:')
    print(f'     scp -i KEY.pem -r ubuntu@IP_EC2:{output_dir}/ ./')

    return label_names


# ════════════════════════════════════════════════════════════════════
# MAIN — Jalankan semua step
# ════════════════════════════════════════════════════════════════════

def main():
    # Step 2: Organize dataset
    mapping, safe_to_original = organize_dataset(PRODUCT_IMAGES_DIR, ORGANIZED_DIR)

    # Hitung kelas
    class_names = sorted([
        d.name for d in (ORGANIZED_DIR / 'train').iterdir()
        if d.is_dir()
    ])
    NUM_CLASSES = len(class_names)
    print(f'\n  Kelas terdeteksi ({NUM_CLASSES}): {class_names[:5]}{"..." if NUM_CLASSES > 5 else ""}')

    # Step 3: Build dataset
    print('\n' + '=' * 65)
    print('  STEP 3: BUILD tf.data PIPELINE')
    print('=' * 65)
    train_ds, n_train = build_dataset(ORGANIZED_DIR, class_names, 'train')
    val_ds,   n_val   = build_dataset(ORGANIZED_DIR, class_names, 'val')
    print(f'  ✅ Train: {n_train} images | Val: {n_val} images')
    print(f'  ✅ Batch size: {BATCH_SIZE}')

    # Class weights (untuk handle imbalanced dataset)
    class_weights = compute_class_weights(train_ds, NUM_CLASSES)

    # Step 4: Build model
    model = build_model(NUM_CLASSES)

    # Step 5: Train
    model, final_val_acc = train_model(model, train_ds, val_ds, class_weights)

    # Simpan Keras model
    keras_path = ARTIFACTS_DIR / 'smartsnack_model.keras'
    model.save(str(keras_path))
    print(f'\n  ✅ Keras model saved: {keras_path}')

    # Step 6: Export TFLite
    tflite_path = export_tflite(model, ARTIFACTS_DIR, quantize=True)

    # Step 7: Generate Flutter assets
    generate_flutter_assets(
        class_names, safe_to_original, mapping,
        tflite_path, ARTIFACTS_DIR, final_val_acc
    )

    print('\n✅ SEMUA SELESAI! Script selesai tanpa error.')


if __name__ == '__main__':
    main()
