
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
VCM-EnergyMap V6.1 - pilote energetique sequence I/P (8 frames).

Mesure :
- Encodage sequence complete I P P P I P P P.
- Decodage sequence complete I P P P I P P P.
- Energie brute CPU Package RAPL.
- Profilage par frame avec V6Profiler.
- Aucune mesure d'IO image ou fichier dans les fenetres.
- Aucun baseline idle ni modele RAM.
"""

from __future__ import annotations

import argparse
import math
import platform
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import torch

from base_codec import BaseLayerCodec
from v6_energy_v61 import WindowsEmiBackend, EnergyReader
from v6_profiling import V6Profiler
from v6_encoder_profiler import encoder_rows
from v6_decoder_profiler import decoder_rows

from experiment_v6_real import (
    load_rgb_tensor,
    make_shapes,
    frame_type,
    write_json,
    write_rows_csv,
    json_safe,
)


def mse_value(a, b):
    a = a.detach().cpu().to(torch.float64)
    b = b.detach().cpu().to(torch.float64)
    return float(torch.mean((a - b) ** 2).item())


def psnr_value(mse):
    if mse == 0:
        return float("inf")
    return float(-10.0 * math.log10(mse))


def main():
    parser = argparse.ArgumentParser(
        description="Pilote V6.1 energetique sur une sequence I/P."
    )
    parser.add_argument("--root", default=".")
    parser.add_argument("--input-dir", default="videos_5/input_png")
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/base/checkpoint_base_1.pth.tar",
    )
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--gop", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--output",
        default="results/v6_ip_sequence_pilot",
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    input_dir = (root / args.input_dir).resolve()
    checkpoint = (root / args.checkpoint).resolve()
    output = (root / args.output).resolve()

    if args.frames < 1:
        raise ValueError("--frames doit etre >= 1.")
    if args.gop < 2:
        raise ValueError("--gop doit etre >= 2.")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint absent : {checkpoint}")

    image_paths = [
        input_dir / f"frame_{i:03d}.png"
        for i in range(1, args.frames + 1)
    ]
    for path in image_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Image absente : {path}")

    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"Le dossier de sortie n'est pas vide : {output}"
        )
    output.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(args.threads)
    device = "cpu"

    print("=== VCM-EnergyMap V6.1 - pilote sequence I/P ===")
    print(f"Python      : {sys.version.split()[0]}")
    print(f"PyTorch     : {torch.__version__}")
    print(f"Plateforme  : {platform.platform()}")
    print(f"Device      : {device}")
    print(f"Checkpoint  : {checkpoint}")
    print(f"Images      : {len(image_paths)}")
    print(f"GOP         : {args.gop}")
    print(f"Sortie      : {output}")

    # Chargement de toutes les images hors mesure.
    tensors = []
    width = height = None

    for path in image_paths:
        x, w, h = load_rgb_tensor(path, device)
        if width is None:
            width, height = w, h
        elif (w, h) != (width, height):
            raise ValueError(
                f"Resolution incoherente pour {path.name}: {w}x{h}"
            )
        tensors.append(x)

    print(f"Resolution  : {width}x{height}")

    # Construction et chargement du codec hors mesure.
    enc = BaseLayerCodec("enc", root=str(root), closed_gop=False)
    checkpoint_info_enc = enc.load_checkpoint(str(checkpoint))

    dec = BaseLayerCodec("dec", root=str(root), closed_gop=False)
    checkpoint_info_dec = dec.load_checkpoint(str(checkpoint))

    # Echauffement I puis P hors mesure.
    print("Echauffement I/P hors mesure...")
    warmup_records = []

    for idx in range(2):
        warmup_records.append(
            enc.encode_frame(tensors[idx], idx, args.gop, prof=None)
        )

    warmup_shapes = make_shapes(
        [record["shapes"] for record in warmup_records]
    )

    for idx, record in enumerate(warmup_records):
        dec.decode_frame(
            record["payload"],
            record["ranges"],
            idx,
            args.gop,
            warmup_shapes,
            (height, width),
            prof=None,
        )

    # Reinitialisation des deux sequences apres echauffement.
    enc.reset_sequence()
    dec.reset_sequence()
    print("Sequences reinitialisees.")

    # Backend RAPL materiel.
    backend = WindowsEmiBackend(pkg_channel="RAPL_Package0_PKG")
    backend_info = backend.describe()
    channel_names = list(backend.channel_names())

    if backend_info.get("is_simulated") is not False:
        raise RuntimeError(
            f"Backend non confirme comme materiel reel : {backend_info}"
        )
    if "RAPL_Package0_PKG" not in channel_names:
        raise RuntimeError(
            f"Canal RAPL Package absent : {channel_names}"
        )

    # Profilers independants, meme backend physique.
    enc_reader = EnergyReader(
        backend, pkg_channel="RAPL_Package0_PKG"
    )
    dec_reader = EnergyReader(
        backend, pkg_channel="RAPL_Package0_PKG"
    )
    enc_prof = V6Profiler(enc_reader, device=device)
    dec_prof = V6Profiler(dec_reader, device=device)

    # ---------------------------------------------------------
    # 1. Encodage de toute la sequence, dans l'ordre temporel.
    # ---------------------------------------------------------
    print("\nMesure ENCODAGE sequence...")
    encoded_records = []

    for idx, x in enumerate(tensors):
        typ = frame_type(idx, args.gop)
        print(f"  Encode frame {idx + 1}/{args.frames} ({typ})")

        with enc_prof.frame(idx, typ, "enc"):
            record = enc.encode_frame(
                x, idx, args.gop, prof=enc_prof
            )

        encoded_records.append(record)

    # Formes communes necessaires au decodeur.
    shapes = make_shapes(
        [record["shapes"] for record in encoded_records]
    )

    # ---------------------------------------------------------
    # 2. Decodage de toute la sequence, dans l'ordre temporel.
    # ---------------------------------------------------------
    print("\nMesure DECODAGE sequence...")
    reconstructions = []

    for idx, record in enumerate(encoded_records):
        typ = frame_type(idx, args.gop)
        print(f"  Decode frame {idx + 1}/{args.frames} ({typ})")

        with dec_prof.frame(idx, typ, "dec"):
            reconstruction = dec.decode_frame(
                record["payload"],
                record["ranges"],
                idx,
                args.gop,
                shapes,
                (height, width),
                prof=dec_prof,
            )

        if not isinstance(reconstruction, torch.Tensor):
            raise TypeError(
                f"Frame {idx}: reconstruction non Tensor."
            )
        if tuple(reconstruction.shape[-2:]) != (height, width):
            raise RuntimeError(
                f"Resolution reconstruite incorrecte frame {idx}."
            )

        reconstructions.append(reconstruction)

    # ---------------------------------------------------------
    # 3. Controles et metriques hors fenetres energetiques.
    # ---------------------------------------------------------
    if len(enc_prof.energy_frames) != args.frames:
        raise RuntimeError(
            f"Frames energetiques encodeur inattendues : "
            f"{len(enc_prof.energy_frames)}"
        )
    if len(dec_prof.energy_frames) != args.frames:
        raise RuntimeError(
            f"Frames energetiques decodeur inattendues : "
            f"{len(dec_prof.energy_frames)}"
        )

    metrics_rows = []
    payload_total = 0

    for idx, (x, record, reconstruction) in enumerate(
        zip(tensors, encoded_records, reconstructions)
    ):
        encoder_rec = record.get("rec")
        if not isinstance(encoder_rec, torch.Tensor):
            raise TypeError(
                f"encoded_records[{idx}]['rec'] n'est pas un Tensor."
            )

        if encoder_rec.shape != reconstruction.shape:
            raise RuntimeError(
                f"Dimensions encodeur/decodeur differentes frame {idx}."
            )

        original_mse = mse_value(x, reconstruction)
        identity_mse = mse_value(encoder_rec, reconstruction)
        payload_bytes = len(record["payload"])
        payload_total += payload_bytes

        metrics_rows.append({
            "frame_index": idx,
            "frame_name": image_paths[idx].name,
            "frame_type": frame_type(idx, args.gop),
            "payload_bytes": payload_bytes,
            "est_bits": record.get("est_bits"),
            "coded_bits": record.get("coded_bits"),
            "original_vs_reconstruction_mse": original_mse,
            "original_vs_reconstruction_psnr_db": psnr_value(original_mse),
            "encoder_vs_decoder_mse": identity_mse,
            "encoder_vs_decoder_psnr_db": psnr_value(identity_mse),
            "identity_check": identity_mse == 0.0,
        })

    # ---------------------------------------------------------
    # 4. Export des decompositions par frame.
    # ---------------------------------------------------------
    all_enc_rows = []
    all_dec_rows = []
    raw_frames = []

    for idx in range(args.frames):
        fe_enc = enc_prof.energy_frames[idx]
        fe_dec = dec_prof.energy_frames[idx]

        typ = frame_type(idx, args.gop)

        rows_enc = encoder_rows(
            fe_enc,
            baseline=None,
            resolution=None,
            ram=None,
            validation_status="PENDING_COUNTER_RESOLUTION",
            extra={
                "pilot": True,
                "frame_index": idx,
                "frame_type": typ,
            },
        )
        rows_dec = decoder_rows(
            fe_dec,
            baseline=None,
            resolution=None,
            ram=None,
            validation_status="PENDING_COUNTER_RESOLUTION",
            extra={
                "pilot": True,
                "frame_index": idx,
                "frame_type": typ,
            },
        )

        all_enc_rows.extend(rows_enc)
        all_dec_rows.extend(rows_dec)

        raw_frames.append({
            "frame_index": idx,
            "frame_type": typ,
            "encoder": fe_enc,
            "decoder": fe_dec,
            "encoder_partition_check": fe_enc.check(),
            "decoder_partition_check": fe_dec.check(),
        })

    write_rows_csv(
        output / "encoder_components.csv", all_enc_rows
    )
    write_rows_csv(
        output / "decoder_components.csv", all_dec_rows
    )
    write_rows_csv(
        output / "frames_metrics.csv", metrics_rows
    )
    write_json(
        output / "rapl_frames_raw.json",
        {"frames": raw_frames},
    )

    # Totaux payload et bitrate spatial moyen (bits/pixel).
    total_pixels = args.frames * width * height
    payload_bpp = (payload_total * 8) / total_pixels

    metadata = {
        "experiment": "VCM-EnergyMap V6.1 I/P sequence pilot",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "COMPLETED_SEQUENCE_PILOT",
        "is_full_experiment": False,
        "measured_frames": args.frames,
        "frame_types": [
            frame_type(i, args.gop) for i in range(args.frames)
        ],
        "gop": args.gop,
        "resolution": {"width": width, "height": height},
        "input_dir": str(input_dir),
        "checkpoint": str(checkpoint),
        "checkpoint_load_encoder": checkpoint_info_enc,
        "checkpoint_load_decoder": checkpoint_info_dec,
        "device": device,
        "torch_version": torch.__version__,
        "python_version": sys.version,
        "platform": platform.platform(),
        "threads": args.threads,
        "warmup": {
            "frames": ["frame_001.png", "frame_002.png"],
            "types": ["I", "P"],
            "measured": False,
            "sequence_reset_after": True,
        },
        "measurement_order": [
            "complete_encoder_sequence",
            "complete_decoder_sequence",
        ],
        "energy_backend": backend_info,
        "energy_channel": "RAPL_Package0_PKG",
        "energy_scope": (
            "CPU package gross energy from RAPL; package-level counter, "
            "not process-specific and not whole-system energy."
        ),
        "energy_reportable": False,
        "energy_resolution_status": "PENDING_COUNTER_RESOLUTION",
        "idle_baseline_used": False,
        "ram_energy_used": False,
        "payload_total_bytes": payload_total,
        "payload_bpp": payload_bpp,
        "encoder_decoder_identity_all_frames": all(
            row["identity_check"] for row in metrics_rows
        ),
        "metrics_rows": len(metrics_rows),
        "encoder_component_rows": len(all_enc_rows),
        "decoder_component_rows": len(all_dec_rows),
        "limitations": [
            "Pilote d'integration sur une sequence courte, pas une campagne.",
            "Les deltas RAPL sont CPU Package, pas energie du processus seul.",
            "La resolution/incertitude du compteur reste a valider.",
            "Aucune baseline idle ni energie RAM modelisee.",
            "Les segments non attribues restent visibles.",
            "Ne pas additionner les lignes group aux lignes composants.",
            "Payload bpp exclut le conteneur VCMB et ses metadonnees.",
            "Les mesures encodeur et decodeur sont deux fenetres distinctes.",
        ],
    }

    write_json(output / "metadata.json", metadata)

    print("\n=== PILOTE I/P TERMINE ===")
    print(f"Frames mesures       : {args.frames}")
    print(f"Types                : {metadata['frame_types']}")
    print(f"Payload total        : {payload_total} octets")
    print(f"Payload bpp          : {payload_bpp:.8f}")
    print(
        "Identite encodeur/decodeur : "
        f"{metadata['encoder_decoder_identity_all_frames']}"
    )
    print(f"Lignes encodeur      : {len(all_enc_rows)}")
    print(f"Lignes decodeur      : {len(all_dec_rows)}")
    print("Energie reportable   : False (resolution compteur en attente)")
    print(f"Resultats            : {output}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(
            f"\n[ERREUR] {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        traceback.print_exc()
        raise
