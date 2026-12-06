
#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
VCM-EnergyMap — Validation fonctionnelle d'une séquence I/P.

Objectifs :
- Tester 8 images avec BaseLayerCodec.
- Vérifier l'enchaînement I/P avec GOP=4.
- Comparer les reconstructions de l'encodeur et du décodeur.
- Vérifier les dimensions et la consommation du payload.
- Exporter les résultats CSV et JSON.

Important :
Ce test valide le fonctionnement du codec.
Il ne mesure pas encore l'énergie.
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from base_codec import BaseLayerCodec


def natural_key(path):
    """Tri naturel : frame_2 avant frame_10."""
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    ]


def load_rgb_tensor(path, device):
    """Charge une image RGB et la convertit en Tensor [0,1]."""
    image = Image.open(path).convert("RGB")
    array = np.asarray(image, dtype=np.float32) / 255.0

    tensor = torch.from_numpy(array)
    tensor = tensor.permute(2, 0, 1)
    tensor = tensor.unsqueeze(0).contiguous()

    return tensor.to(device), image.width, image.height


def make_shapes(shapes_list):
    """
    Fusionne les informations de formes du codec.
    Retire la dimension batch comme dans experiment_v6_real.py.
    """
    merged = {}

    for shapes in shapes_list:
        for key, value in shapes.items():
            try:
                merged[key] = tuple(value[1:])
            except Exception:
                merged[key] = tuple(value)

    return merged


def main():

    parser = argparse.ArgumentParser(
        description="Test fonctionnel BaseLayerCodec I/P"
    )

    parser.add_argument(
        "--root",
        default=".",
        help="Racine du projet svc_code"
    )

    parser.add_argument(
        "--input-dir",
        default="videos_5/input_png",
        help="Dossier des images PNG"
    )

    parser.add_argument(
        "--num-frames",
        type=int,
        default=8
    )

    parser.add_argument(
        "--gop",
        type=int,
        default=4
    )

    parser.add_argument(
        "--checkpoint",
        default="checkpoints/base/checkpoint_base_1.pth.tar"
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=2
    )

    parser.add_argument(
        "--output-dir",
        default="results/sequence_ip_test"
    )

    args = parser.parse_args()

    if args.num_frames < 2:
        raise ValueError("num-frames doit être >= 2")

    if args.gop < 2:
        raise ValueError("gop doit être >= 2")

    root = Path(args.root).resolve()

    input_dir = (root / args.input_dir).resolve()
    checkpoint = (root / args.checkpoint).resolve()
    output_dir = (root / args.output_dir).resolve()

    if not input_dir.is_dir():
        raise FileNotFoundError(
            f"Dossier absent : {input_dir}"
        )

    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Checkpoint absent : {checkpoint}"
        )

    paths = sorted(
        input_dir.glob("*.png"),
        key=natural_key
    )[:args.num_frames]

    if len(paths) != args.num_frames:
        raise RuntimeError(
            f"{args.num_frames} images demandées, "
            f"mais {len(paths)} trouvées."
        )

    torch.set_num_threads(args.threads)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 65)
    print("TEST FONCTIONNEL BASE LAYER — SÉQUENCE I/P")
    print("=" * 65)

    print("Racine      :", root)
    print("Images      :", len(paths))
    print("GOP         :", args.gop)
    print("Device      :", device)
    print("Checkpoint  :", checkpoint)

    # --------------------------------------------------
    # 1. Chargement des images
    # --------------------------------------------------

    frames = []

    width = None
    height = None

    for path in paths:

        tensor, w, h = load_rgb_tensor(path, device)

        if width is None:
            width = w
            height = h

        elif (w, h) != (width, height):
            raise ValueError(
                f"Résolution différente pour {path.name}"
            )

        frames.append((path, tensor))

    print(f"Résolution : {width}x{height}")

    # --------------------------------------------------
    # 2. Construction encodeur et décodeur
    # --------------------------------------------------

    print("\nChargement des codecs...")

    enc = BaseLayerCodec(
        "enc",
        root=str(root),
        closed_gop=False
    )

    info_enc = enc.load_checkpoint(str(checkpoint))

    dec = BaseLayerCodec(
        "dec",
        root=str(root),
        closed_gop=False
    )

    info_dec = dec.load_checkpoint(str(checkpoint))

    enc.eval()
    dec.eval()

    enc.reset_sequence()
    dec.reset_sequence()

    print("Encodeur et décodeur chargés.")

    # --------------------------------------------------
    # 3. Encodage et décodage de la séquence
    # --------------------------------------------------

    rows = []

    payload_total = 0

    all_ok = True

    for idx, (path, original) in enumerate(frames):

        expected_type = (
            "I" if idx % args.gop == 0 else "P"
        )

        print(
            f"\n[{idx + 1}/{len(frames)}] "
            f"{path.name} — attendu : {expected_type}"
        )

        # Encodage
        encoded = enc.encode_frame(
            original,
            idx,
            args.gop,
            prof=None
        )

        actual_type = encoded["type"]

        if actual_type != expected_type:
            raise RuntimeError(
                f"Type incorrect : {actual_type}, "
                f"attendu : {expected_type}"
            )

        payload = encoded["payload"]

        if not isinstance(payload, (bytes, bytearray)):
            raise TypeError("Payload invalide.")

        ranges = encoded["ranges"]

        shapes = make_shapes([
            encoded["shapes"]
        ])

        # Décodage
        decoded = dec.decode_frame(
            payload=payload,
            ranges=ranges,
            idx=idx,
            gop=args.gop,
            shapes=shapes,
            hw=(height, width),
            prof=None
        )

        local_rec = encoded["rec"]

        if not isinstance(decoded, torch.Tensor):
            raise TypeError("Décodage : Tensor attendu.")

        if tuple(decoded.shape) != tuple(local_rec.shape):
            raise RuntimeError(
                f"Dimensions différentes : "
                f"encodeur={tuple(local_rec.shape)}, "
                f"décodeur={tuple(decoded.shape)}"
            )

        if tuple(decoded.shape[-2:]) != (height, width):
            raise RuntimeError(
                "Résolution décodée incorrecte."
            )

        # Comparaison reconstruction encodeur/décodeur
        difference = (
            local_rec.detach().float()
            - decoded.detach().float()
        )

        mse = float(
            torch.mean(difference.square()).item()
        )

        max_abs = float(
            torch.max(torch.abs(difference)).item()
        )

        payload_bytes = len(payload)

        payload_total += payload_bytes

        if mse == 0:
            psnr = None
        else:
            psnr = float(-10.0 * np.log10(mse))

        frame_ok = mse <= 1e-10

        all_ok = all_ok and frame_ok

        row = {
            "index": idx,
            "filename": path.name,
            "frame_type": actual_type,
            "payload_bytes": payload_bytes,
            "payload_bits": payload_bytes * 8,
            "encoder_decoder_mse": mse,
            "encoder_decoder_psnr_db": psnr,
            "max_abs_difference": max_abs,
            "reconstruction_height": int(decoded.shape[-2]),
            "reconstruction_width": int(decoded.shape[-1]),
            "identity_check_pass": frame_ok
        }

        rows.append(row)

        print(
            f"Type={actual_type} | "
            f"Payload={payload_bytes} octets | "
            f"MSE={mse:.12g} | "
            f"Diff max={max_abs:.12g} | "
            f"{'OK' if frame_ok else 'À EXAMINER'}"
        )

    # --------------------------------------------------
    # 4. Export CSV et JSON
    # --------------------------------------------------

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    csv_path = output_dir / "sequence_ip_frames.csv"

    json_path = output_dir / "sequence_ip_summary.json"

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "test": "BaseLayerCodec I/P functional sequence test",
        "is_full_experiment": False,
        "energy_measured": False,
        "num_frames": len(rows),
        "gop": args.gop,
        "resolution": {
            "width": width,
            "height": height
        },
        "device": str(device),
        "torch_version": torch.__version__,
        "threads": args.threads,
        "checkpoint": str(checkpoint),
        "input_dir": str(input_dir),
        "frame_types": [
            row["frame_type"] for row in rows
        ],
        "total_payload_bytes": payload_total,
        "total_payload_bits": payload_total * 8,
        "mean_payload_bytes_per_frame": (
            payload_total / len(rows)
        ),
        "all_encoder_decoder_identity_checks_pass": all_ok,
        "max_encoder_decoder_mse": max(
            row["encoder_decoder_mse"] for row in rows
        ),
        "max_abs_difference_over_sequence": max(
            row["max_abs_difference"] for row in rows
        ),
        "checkpoint_load_encoder": info_enc,
        "checkpoint_load_decoder": info_dec,
        "frames": rows,
        "interpretation": (
            "Le payload compte uniquement les octets retournés "
            "par le codec. Ce test est fonctionnel et ne mesure "
            "pas l'énergie ni le débit complet de transport."
        )
    }

    with json_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )

    # --------------------------------------------------
    # 5. Résumé final
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("RÉSULTAT GLOBAL")
    print("=" * 65)

    print("Images traitées :", len(rows))

    print(
        "Types :",
        " ".join(row["frame_type"] for row in rows)
    )

    print(
        f"Payload cumulé : {payload_total} octets "
        f"({payload_total * 8} bits)"
    )

    print(
        "MSE encodeur/décodeur maximum :",
        f"{summary['max_encoder_decoder_mse']:.12g}"
    )

    print(
        "Différence absolue maximale :",
        f"{summary['max_abs_difference_over_sequence']:.12g}"
    )

    print(
        "Contrôle identité :",
        "OK" if all_ok else "À EXAMINER"
    )

    print("\nFichiers générés :")
    print(csv_path)
    print(json_path)

    print("\nÉnergie : NON MESURÉE")

    print("=" * 65)


if __name__ == "__main__":

    try:
        main()

    except Exception as exc:
        print(f"\nERREUR : {exc}", file=sys.stderr)
        raise
