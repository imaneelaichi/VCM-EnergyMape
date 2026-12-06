from pathlib import Path
from datetime import datetime
import csv
import time

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from models.common import DetectMultiBackend
from utils.augmentations import letterbox
from utils.general import non_max_suppression


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

WEIGHTS = ROOT / "yolov5s.pt"

SEQUENCES = {
    "S2_low": ROOT / "videos_visdrone_normalized" / "S2_low",
    "S3_medium": ROOT / "videos_visdrone_normalized" / "S3_medium",
    "S4_high": ROOT / "videos_visdrone_normalized" / "S4_high",
}

DEVICE = torch.device("cpu")

IMAGE_SIZE = 640
CONF_THRES = 0.25
IOU_NMS_THRES = 0.45

# Classes COCO du modèle YOLOv5s
CLASSES = [0, 2]
CLASS_NAMES = {
    0: "person",
    2: "car",
}

N_IMAGES = 8


# ============================================================
# DOSSIER DE SORTIE UNIQUE
# ============================================================

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

OUTPUT_DIR = (
    ROOT / "results" / "VCM_EnergyMap"
    / f"YOLO_VisDrone_smoke_test_{timestamp}"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=False)


# ============================================================
# VERIFICATIONS
# ============================================================

print("=" * 65)
print("TEST YOLOv5s - VISDRONE")
print("=" * 65)

if not WEIGHTS.exists():
    raise FileNotFoundError(f"Poids YOLO introuvables : {WEIGHTS}")

for name, folder in SEQUENCES.items():
    if not folder.exists():
        raise FileNotFoundError(f"Dossier introuvable : {folder}")

print("Poids :", WEIGHTS)
print("Device :", DEVICE)
print("Taille d'entrée :", IMAGE_SIZE)
print("Seuil confiance :", CONF_THRES)
print("Classes COCO :", CLASSES)
print("Sortie :", OUTPUT_DIR)


# ============================================================
# CHARGEMENT YOLO
# ============================================================

print("\nChargement du modèle YOLOv5s...")

model = DetectMultiBackend(
    weights=str(WEIGHTS),
    device=DEVICE,
    dnn=False,
    data=None,
    fp16=False,
)

model.eval()

print("Modèle chargé avec succès.")
print("Noms des classes du modèle :", model.names)


# ============================================================
# PREPARATION DES CSV
# ============================================================

summary_rows = []
detection_rows = []


# ============================================================
# TRAITEMENT DES TROIS SEQUENCES
# ============================================================

for sequence_name, image_dir in SEQUENCES.items():

    print("\n" + "=" * 65)
    print("SEQUENCE :", sequence_name)
    print("=" * 65)

    images = sorted(
        image_dir.glob("*.png"),
        key=lambda p: p.name
    )

    if not images:
        raise RuntimeError(f"Aucune image PNG dans {image_dir}")

    # Sélection de 8 images réparties dans la séquence
    indices = np.linspace(
        0, len(images) - 1,
        num=min(N_IMAGES, len(images)),
        dtype=int
    )

    selected_images = [images[i] for i in indices]

    print("Images disponibles :", len(images))
    print("Images sélectionnées :", len(selected_images))

    sequence_output = OUTPUT_DIR / sequence_name
    sequence_output.mkdir(parents=True, exist_ok=True)

    total_detections = 0
    total_person = 0
    total_car = 0

    for image_index, image_path in enumerate(selected_images, start=1):

        image = Image.open(image_path).convert("RGB")
        image_rgb = np.asarray(image)

        height, width = image_rgb.shape[:2]

        # Prétraitement YOLOv5
        letterboxed, ratio, pad = letterbox(
            image_rgb,
            new_shape=(IMAGE_SIZE, IMAGE_SIZE),
            auto=False
        )

        tensor = (
            torch.from_numpy(letterboxed)
            .permute(2, 0, 1)
            .contiguous()
            .float()
            .unsqueeze(0)
            .to(DEVICE) / 255.0
        )

        # Inférence + NMS
        start = time.perf_counter()

        with torch.inference_mode():
            prediction = model(tensor)

            if isinstance(prediction, (tuple, list)):
                prediction = prediction[0]

            detections = non_max_suppression(
                prediction,
                CONF_THRES,
                IOU_NMS_THRES,
                classes=CLASSES,
            )[0]

        elapsed = time.perf_counter() - start

        detections = detections.clone()

        # Retour aux coordonnées de l'image originale
        if len(detections):
            gain = ratio[0]
            pad_x, pad_y = pad

            detections[:, [0, 2]] -= pad_x
            detections[:, [1, 3]] -= pad_y
            detections[:, :4] /= gain

            detections[:, [0, 2]].clamp_(0, width)
            detections[:, [1, 3]].clamp_(0, height)

        # Dessin des détections
        annotated = Image.fromarray(image_rgb.copy())
        draw = ImageDraw.Draw(annotated)

        try:
            font = ImageFont.truetype("arial.ttf", 14)
        except OSError:
            font = ImageFont.load_default()

        count_person = 0
        count_car = 0

        for det in detections.cpu():

            x1, y1, x2, y2, confidence, cls = det.tolist()

            class_id = int(cls)
            class_name = CLASS_NAMES.get(class_id, str(class_id))

            if class_id == 0:
                count_person += 1
            elif class_id == 2:
                count_car += 1

            draw.rectangle(
                (x1, y1, x2, y2),
                outline="red",
                width=2
            )

            draw.text(
                (x1, max(0, y1 - 17)),
                f"{class_name} {confidence:.2f}",
                fill="red",
                font=font
            )

            detection_rows.append({
                "sequence": sequence_name,
                "image": image_path.name,
                "class_id": class_id,
                "class_name": class_name,
                "confidence": round(confidence, 6),
                "x1": round(x1, 2),
                "y1": round(y1, 2),
                "x2": round(x2, 2),
                "y2": round(y2, 2),
            })

        annotated_path = sequence_output / image_path.name
        annotated.save(annotated_path)

        count = len(detections)

        total_detections += count
        total_person += count_person
        total_car += count_car

        summary_rows.append({
            "sequence": sequence_name,
            "image": image_path.name,
            "detections": count,
            "person": count_person,
            "car": count_car,
            "inference_seconds": round(elapsed, 6),
            "image_width": width,
            "image_height": height,
        })

        print(
            f"[{image_index}/{len(selected_images)}] "
            f"{image_path.name} | "
            f"person={count_person} | "
            f"car={count_car} | "
            f"total={count} | "
            f"time={elapsed:.3f}s"
        )

    print("\nRésumé", sequence_name)
    print("Total personnes :", total_person)
    print("Total voitures :", total_car)
    print("Total détections :", total_detections)


# ============================================================
# EXPORT CSV
# ============================================================

summary_file = OUTPUT_DIR / "per_image_summary.csv"
detections_file = OUTPUT_DIR / "detections_details.csv"

with summary_file.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "sequence", "image", "detections",
            "person", "car", "inference_seconds",
            "image_width", "image_height"
        ]
    )
    writer.writeheader()
    writer.writerows(summary_rows)

with detections_file.open("w", newline="", encoding="utf-8-sig") as f:
    fields = [
        "sequence", "image", "class_id", "class_name",
        "confidence", "x1", "y1", "x2", "y2"
    ]

    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(detection_rows)


# ============================================================
# BILAN FINAL
# ============================================================

print("\n" + "=" * 65)
print("TEST YOLO VISDRONE TERMINE")
print("=" * 65)

print("Images traitées :", len(summary_rows))
print("Détections totales :", len(detection_rows))
print("Résumé CSV :", summary_file)
print("Détails CSV :", detections_file)
print("Images annotées :", OUTPUT_DIR)

print("\nAucune annotation GT ni métrique mAP utilisée.")
print("Ce test valide uniquement le fonctionnement de YOLO.")
