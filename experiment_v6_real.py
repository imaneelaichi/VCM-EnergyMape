#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
experiment_v6_real.py
VCM-EnergyMap — pilote réel V6.1 (intégration matérielle, une image I).

- Encodeur et décodeur BaseLayerCodec inchangés.
- Compteur RAPL CPU Package via WindowsEmiBackend.
- Échauffement I/P hors mesure, puis reset des séquences.
- Fenêtres V6Profiler limitées aux appels encode_frame / decode_frame.
- Entrée, préparation du tenseur et validation hors mesure.
- Aucun baseline idle ni modèle RAM injecté.
- Les énergies sont des deltas bruts RAPL Package, non spécifiques au processus.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import sys
import traceback
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from base_codec import BaseLayerCodec
from v6_energy_v61 import WindowsEmiBackend, EnergyReader
from v6_profiling import V6Profiler
from v6_encoder_profiler import encoder_rows
from v6_decoder_profiler import decoder_rows


def json_safe(value: Any):
    """Convertit récursivement les objets usuels en valeurs JSON sérialisables."""
    if is_dataclass(value):
        return json_safe(asdict(value))
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, (str, int, float, bool)) or value is None:
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    # NumPy scalars et types similaires
    try:
        return value.item()
    except Exception:
        return repr(value)


def write_json(path: Path, data: Any):
    path.write_text(
        json.dumps(json_safe(data), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def csv_value(value: Any):
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(json_safe(value), ensure_ascii=False)
    if value is None:
        return ""
    if isinstance(value, float) and not math.isfinite(value):
        return ""
    return value


def write_rows_csv(path: Path, rows: list[dict]):
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    # Union ordonnée des colonnes pour préserver toutes les informations.
    fields = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: csv_value(v) for k, v in row.items()})


def load_rgb_tensor(path: Path, device: str = "cpu"):
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        width, height = rgb.size
        # Conversion PIL -> Tensor sans dépendance à torchvision.
        import numpy as np
        arr = np.asarray(rgb, dtype=np.uint8).copy()
    x = torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
    return x.to(device), width, height


def make_shapes(shapes_list):
    merged = {}
    for shapes in shapes_list:
        for key, value in shapes.items():
            # Le codec stocke des formes dont le premier élément correspond
            # à la dimension batch ; decode_frame attend la forme sans batch.
            try:
                merged[key] = tuple(value[1:])
            except Exception:
                merged[key] = tuple(value)
    return merged


def frame_type(idx: int, gop: int):
    return "I" if idx % gop == 0 else "P"


def main():
    parser = argparse.ArgumentParser(
        description="Pilote réel V6.1 : profilage RAPL d'une image I Base Layer."
    )
    parser.add_argument("--root", default=".", help="Racine du projet VCM")
    parser.add_argument(
        "--input",
        default="videos_5/input_png/frame_001.png",
        help="Image PNG d'entrée (défaut : frame_001.png)",
    )
    parser.add_argument(
        "--warmup-dir",
        default="videos_5/input_png",
        help="Dossier contenant frame_001.png et frame_002.png pour l'échauffement",
    )
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/base/checkpoint_base_1.pth.tar",
        help="Checkpoint Base Layer",
    )
    parser.add_argument("--gop", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--output",
        default="results/v6_real_pilot",
        help="Dossier de sortie (doit être nouveau ou vide)",
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    input_path = (root / args.input).resolve()
    warmup_dir = (root / args.warmup_dir).resolve()
    checkpoint = (root / args.checkpoint).resolve()
    output = (root / args.output).resolve()

    if args.gop < 2:
        raise ValueError("--gop doit être >= 2 pour l'échauffement I puis P.")
    if not input_path.is_file():
        raise FileNotFoundError(f"Image d'entrée absente : {input_path}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint absent : {checkpoint}")
    warmup_paths = [warmup_dir / "frame_001.png", warmup_dir / "frame_002.png"]
    for path in warmup_paths:
        if not path.is_file():
            raise FileNotFoundError(
                f"Image d'échauffement absente : {path}. "
                "Le pilote attend frame_001.png et frame_002.png."
            )
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"Le dossier de sortie n'est pas vide : {output}. "
            "Choisissez un nouveau --output pour ne rien écraser."
        )
    output.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(args.threads)
    device = "cpu"

    print("=== VCM-EnergyMap — pilote V6.1 réel ===")
    print(f"Python       : {sys.version.split()[0]}")
    print(f"PyTorch      : {torch.__version__}")
    print(f"Plateforme   : {platform.platform()}")
    print(f"Device       : {device}")
    print(f"Checkpoint   : {checkpoint}")
    print(f"Image mesurée: {input_path}")
    print(f"Sortie       : {output}")

    # Entrée et préparation hors fenêtre énergétique.
    x, width, height = load_rgb_tensor(input_path, device)
    warmup_tensors = []
    for path in warmup_paths:
        wx, ww, wh = load_rgb_tensor(path, device)
        if (ww, wh) != (width, height):
            raise ValueError(
                f"Dimensions échauffement {path.name} = {ww}x{wh}, "
                f"attendu {width}x{height}."
            )
        warmup_tensors.append(wx)

    print(f"Résolution   : {width}x{height}")
    print(f"Tensor       : {tuple(x.shape)}, min={x.min().item():.6f}, "
          f"max={x.max().item():.6f}")

    # Construction et chargement du codec hors mesure.
    enc = BaseLayerCodec("enc", root=str(root), closed_gop=False)
    checkpoint_info_enc = enc.load_checkpoint(str(checkpoint))
    dec = BaseLayerCodec("dec", root=str(root), closed_gop=False)
    checkpoint_info_dec = dec.load_checkpoint(str(checkpoint))

    # Échauffement réel I puis P, sans V6Profiler et sans collecte énergétique.
    print("Échauffement codec : 2 images (I puis P), hors mesure...")
    warmup_records = []
    for idx, wx in enumerate(warmup_tensors):
        result = enc.encode_frame(wx, idx, args.gop, prof=None)
        warmup_records.append(result)

    warmup_shapes = make_shapes([r["shapes"] for r in warmup_records])
    for idx, result in enumerate(warmup_records):
        dec.decode_frame(
            result["payload"],
            result["ranges"],
            idx,
            args.gop,
            warmup_shapes,
            (height, width),
            prof=None,
        )

    # Réinitialisation obligatoire : la mesure commence sur une séquence neuve.
    enc.reset_sequence()
    dec.reset_sequence()
    print("Échauffement terminé ; séquences encodeur/décodeur réinitialisées.")

    # Contrôle backend : matériel réel uniquement, canal Package attendu.
    backend = WindowsEmiBackend(pkg_channel="RAPL_Package0_PKG")
    backend_info = backend.describe()
    channel_names = list(backend.channel_names())
    if backend_info.get("is_simulated") is not False:
        raise RuntimeError(
            f"Le backend n'est pas confirmé matériel réel : {backend_info}"
        )
    if "RAPL_Package0_PKG" not in channel_names:
        raise RuntimeError(
            f"Canal RAPL Package absent. Canaux disponibles : {channel_names}"
        )

    # Profils indépendants : encodage et décodage.
    enc_reader = EnergyReader(backend, pkg_channel="RAPL_Package0_PKG")
    dec_reader = EnergyReader(backend, pkg_channel="RAPL_Package0_PKG")
    enc_prof = V6Profiler(enc_reader, device=device)
    dec_prof = V6Profiler(dec_reader, device=device)

    # Encodage mesuré : aucune lecture image, prétraitement ou écriture fichier
    # n'est incluse dans la fenêtre.
    print("Mesure ENCODAGE I...")
    with enc_prof.frame(0, "I", "enc"):
        encoded = enc.encode_frame(x, 0, args.gop, prof=enc_prof)

    # Décodage mesuré du payload conservé en mémoire.
    shapes = make_shapes([encoded["shapes"]])
    payload = encoded["payload"]
    ranges = encoded["ranges"]

    print("Mesure DÉCODAGE I...")
    with dec_prof.frame(0, "I", "dec"):
        reconstruction = dec.decode_frame(
            payload,
            ranges,
            0,
            args.gop,
            shapes,
            (height, width),
            prof=dec_prof,
        )

    # Contrôle de sortie hors mesure.
    if not isinstance(reconstruction, torch.Tensor):
        raise TypeError(
            f"decode_frame a retourné {type(reconstruction)}, Tensor attendu."
        )
    if tuple(reconstruction.shape[-2:]) != (height, width):
        raise RuntimeError(
            f"Résolution reconstruite incorrecte : {tuple(reconstruction.shape)}"
        )

    # Comparaison encodeur/decodeur hors des fen?tres ?nerg?tiques.
    encoder_rec = encoded.get("rec")
    if not isinstance(encoder_rec, torch.Tensor):
        raise TypeError("encoded['rec'] doit ?tre un Tensor.")

    if encoder_rec.shape != reconstruction.shape:
        raise RuntimeError(
            f"Dimensions encodeur/decodeur diff?rentes : "
            f"{tuple(encoder_rec.shape)} vs {tuple(reconstruction.shape)}"
        )

    enc_cpu = encoder_rec.detach().cpu().to(torch.float64)
    dec_cpu = reconstruction.detach().cpu().to(torch.float64)
    encoder_decoder_mse = float(torch.mean((enc_cpu - dec_cpu) ** 2).item())
    encoder_decoder_psnr_db = (
        float("inf") if encoder_decoder_mse == 0.0
        else float(-10.0 * torch.log10(torch.tensor(
            encoder_decoder_mse, dtype=torch.float64
        )).item())
    )

    if len(enc_prof.energy_frames) != 1 or len(dec_prof.energy_frames) != 1:
        raise RuntimeError(
            "Nombre inattendu de FrameEnergy : "
            f"enc={len(enc_prof.energy_frames)}, dec={len(dec_prof.energy_frames)}"
        )

    fe_enc = enc_prof.energy_frames[0]
    fe_dec = dec_prof.energy_frames[0]

    # Aucune baseline ni résolution validée n'est injectée.
    enc_rows = encoder_rows(
        fe_enc,
        baseline=None,
        resolution=None,
        ram=None,
        validation_status="PENDING_COUNTER_RESOLUTION",
        extra={"pilot": True, "frame_index": 0},
    )
    dec_rows = decoder_rows(
        fe_dec,
        baseline=None,
        resolution=None,
        ram=None,
        validation_status="PENDING_COUNTER_RESOLUTION",
        extra={"pilot": True, "frame_index": 0},
    )

    write_rows_csv(output / "encoder_components.csv", enc_rows)
    write_rows_csv(output / "decoder_components.csv", dec_rows)

    # Conservation des segments/snapshots bruts pour audit.
    write_json(
        output / "rapl_frame_raw.json",
        {
            "encoder": fe_enc,
            "decoder": fe_dec,
        },
    )

    def frame_check(fe):
        check = fe.check()
        return json_safe(check)

    metadata = {
        "experiment": "VCM-EnergyMap V6.1 real integration pilot",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "COMPLETED_INTEGRATION_PILOT",
        "is_full_experiment": False,
        "measured_frames": 1,
        "frame_type": "I",
        "gop": args.gop,
        "resolution": {"width": width, "height": height},
        "input": str(input_path),
        "checkpoint": str(checkpoint),
        "checkpoint_load_encoder": checkpoint_info_enc,
        "checkpoint_load_decoder": checkpoint_info_dec,
        "device": device,
        "torch_version": torch.__version__,
        "python_version": sys.version,
        "platform": platform.platform(),
        "threads": args.threads,
        "warmup": {
            "frames": [str(p) for p in warmup_paths],
            "types": ["I", "P"],
            "measured": False,
            "sequence_reset_after": True,
        },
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
        "encoder_payload_bytes": len(payload),
        "encoder_est_bits": encoded.get("est_bits"),
        "encoder_coded_bits": encoded.get("coded_bits"),
        "reconstruction_shape": tuple(reconstruction.shape),
        "reconstruction_mse": float(
            torch.mean((reconstruction.detach().cpu() - x.detach().cpu()) ** 2).item()
        ),
        "encoder_decoder_mse": encoder_decoder_mse,
        "encoder_decoder_psnr_db": encoder_decoder_psnr_db,
        "encoder_partition_check": frame_check(fe_enc),
        "decoder_partition_check": frame_check(fe_dec),
        "encoder_rows": len(enc_rows),
        "decoder_rows": len(dec_rows),
        "limitations": [
            "Un seul frame I : test d'intégration, pas une campagne expérimentale.",
            "Les deltas RAPL représentent le CPU Package, pas le processus seul.",
            "La résolution/incertitude du compteur n'est pas encore validée.",
            "Aucune baseline idle ni énergie RAM modélisée n'est appliquée.",
            "Les segments non attribués restent explicitement visibles.",
            "Les lignes d'agrégation/groupes ne doivent pas être additionnées "
            "aux lignes de composants.",
        ],
    }
    write_json(output / "metadata.json", metadata)

    print("\n=== PILOTE TERMINÉ ===")
    print(f"Payload encodé       : {len(payload)} octets")
    print(f"Reconstruction       : {tuple(reconstruction.shape)}")
    print(f"MSE                  : {metadata['reconstruction_mse']:.8g}")
    print(f"Lignes encodeur      : {len(enc_rows)}")
    print(f"Lignes décodeur      : {len(dec_rows)}")
    print(f"Partition encodeur   : {metadata['encoder_partition_check']}")
    print(f"Partition décodeur   : {metadata['decoder_partition_check']}")
    print("Énergie reportable   : False (résolution compteur en attente)")
    print(f"Résultats            : {output}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n[ERREUR] {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        raise
