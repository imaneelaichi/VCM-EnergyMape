
#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
VCM-EnergyMap - Validation du conteneur Base Layer .vcmb.

- Encode une sequence I/P.
- Construit un fichier .vcmb.
- Mesure payload, metadonnees, enregistrements et en-tete.
- Relit le fichier avec BitstreamReader.
- Decode les images depuis le conteneur.
- Compare les reconstructions encodeur/decodeur.
- Exporte CSV et JSON.

Aucune mesure energetique n'est effectuee ici.
"""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from base_codec import BaseLayerCodec
from bitstream import SequenceHeader, BitstreamWriter, BitstreamReader


def natural_key(path):
    """Tri naturel des noms de fichiers."""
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


def normalize_shapes(shapes):
    """
    Convertit les dimensions en (C,H,W).
    Les formes du codec peuvent etre (N,C,H,W) ou (C,H,W).
    """
    result = {}

    for key, value in shapes.items():
        dims = tuple(int(x) for x in value)

        if len(dims) == 4:
            dims = dims[1:]

        if len(dims) != 3:
            raise ValueError(
                f"Forme invalide pour {key}: {dims}"
            )

        result[key] = dims

    return result


def merge_shapes(all_shapes):
    """
    Fusionne les formes I/P pour construire l'en-tete.
    Une meme cle ne doit pas avoir deux dimensions differentes.
    """
    merged = {}

    for shapes in all_shapes:
        normalized = normalize_shapes(shapes)

        for key, dims in normalized.items():
            if key in merged and merged[key] != dims:
                raise ValueError(
                    f"Dimensions contradictoires pour {key}: "
                    f"{merged[key]} et {dims}"
                )

            merged[key] = dims

    if not merged:
        raise ValueError("Aucune forme latente trouvee.")

    return merged


def main():

    parser = argparse.ArgumentParser(
        description="Validation du conteneur Base Layer VCMB"
    )

    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--input-dir",
        default="videos_5/input_png"
    )
    parser.add_argument("--num-frames", type=int, default=8)
    parser.add_argument("--gop", type=int, default=4)
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/base/checkpoint_base_1.pth.tar"
    )
    parser.add_argument("--ckpt-id", type=int, default=1)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--output-dir",
        default="results/sequence_ip_container_test"
    )

    args = parser.parse_args()

    if args.num_frames < 2:
        raise ValueError("num-frames doit etre >= 2")

    if args.gop < 2:
        raise ValueError("gop doit etre >= 2")

    root = Path(args.root).resolve()
    input_dir = (root / args.input_dir).resolve()
    checkpoint = (root / args.checkpoint).resolve()
    output_dir = (root / args.output_dir).resolve()

    if not input_dir.is_dir():
        raise FileNotFoundError(f"Dossier absent : {input_dir}")

    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint absent : {checkpoint}")

    paths = sorted(
        input_dir.glob("*.png"),
        key=natural_key
    )[:args.num_frames]

    if len(paths) != args.num_frames:
        raise RuntimeError(
            f"{args.num_frames} images demandees, "
            f"{len(paths)} trouvees."
        )

    torch.set_num_threads(args.threads)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    bitstream_path = output_dir / "sequence_ip.vcmb"
    csv_path = output_dir / "sequence_ip_container_frames.csv"
    json_path = output_dir / "sequence_ip_container_summary.json"

    print("=" * 70)
    print("VCM-ENERGYMAP - TEST DU CONTENEUR VCMB")
    print("=" * 70)
    print("Images      :", len(paths))
    print("GOP         :", args.gop)
    print("Device      :", device)
    print("Checkpoint  :", checkpoint)
    print("Sortie      :", output_dir)

    # --------------------------------------------------
    # 1. Chargement des images
    # --------------------------------------------------

    frames = []
    width = None
    height = None

    for path in paths:
        tensor, w, h = load_rgb_tensor(path, device)

        if width is None:
            width, height = w, h
        elif (w, h) != (width, height):
            raise ValueError(
                f"Resolution differente pour {path.name}"
            )

        frames.append((path, tensor))

    print(f"Resolution  : {width}x{height}")

    # --------------------------------------------------
    # 2. Construction encodeur et decodeur
    # --------------------------------------------------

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

    print("Encodeur et decodeur charges.")

    # --------------------------------------------------
    # 3. Encodage de la sequence
    # --------------------------------------------------

    encoded_frames = []
    all_shapes = []

    for idx, (path, original) in enumerate(frames):

        expected_type = "I" if idx % args.gop == 0 else "P"

        print(
            f"\nEncodage [{idx + 1}/{len(frames)}] "
            f"{path.name} - attendu {expected_type}"
        )

        encoded = enc.encode_frame(
            original,
            idx,
            args.gop,
            prof=None
        )

        if encoded["type"] != expected_type:
            raise RuntimeError(
                f"Type incorrect a l'image {idx}: "
                f"{encoded['type']} au lieu de {expected_type}"
            )

        payload = encoded["payload"]

        if not isinstance(payload, (bytes, bytearray)):
            raise TypeError("Payload invalide.")

        ranges = [
            (int(lo), int(hi))
            for lo, hi in encoded["ranges"]
        ]

        frame_shapes = normalize_shapes(encoded["shapes"])
        all_shapes.append(encoded["shapes"])

        encoded_frames.append({
            "index": idx,
            "path": path,
            "type": encoded["type"],
            "payload": bytes(payload),
            "ranges": ranges,
            "shapes": frame_shapes,
            "rec": encoded["rec"].detach().cpu()
        })

        print(
            f"  Type={encoded['type']} | "
            f"Payload={len(payload)} octets | "
            f"Ranges={len(ranges)}"
        )

    # --------------------------------------------------
    # 4. Construction de l'en-tete et du fichier VCMB
    # --------------------------------------------------

    sequence_shapes = merge_shapes(all_shapes)

    header = SequenceHeader(
        width=width,
        height=height,
        n_frames=len(encoded_frames),
        gop=args.gop,
        ckpt_id=args.ckpt_id,
        closed_gop=False,
        shapes=sequence_shapes
    )

    writer = BitstreamWriter(
        str(bitstream_path),
        header
    )

    record_sizes = []

    for item in encoded_frames:
        record_bytes = writer.add_frame(
            item["payload"],
            item["ranges"]
        )

        record_sizes.append(record_bytes)

    write_info = writer.close()

    actual_file_bytes = bitstream_path.stat().st_size

    if actual_file_bytes != write_info["total_bytes"]:
        raise RuntimeError(
            "La taille physique du fichier ne correspond pas "
            "a la taille annoncee par BitstreamWriter."
        )

    print("\nFichier VCMB ecrit :", bitstream_path)
    print("Taille totale      :", actual_file_bytes, "octets")
    print("Taille en-tete     :", write_info["header_bytes"], "octets")
    print("Taille records     :", write_info["frames_bytes"], "octets")

    # --------------------------------------------------
    # 5. Relecture et decodage depuis le fichier VCMB
    # --------------------------------------------------

    reader = BitstreamReader(str(bitstream_path))

    try:
        read_header = reader.header

        if read_header.n_frames != len(encoded_frames):
            raise RuntimeError("Nombre d'images incorrect dans l'en-tete.")

        if read_header.gop != args.gop:
            raise RuntimeError("GOP incorrect dans l'en-tete.")

        if read_header.width != width or read_header.height != height:
            raise RuntimeError("Resolution incorrecte dans l'en-tete.")

        if read_header.shapes != sequence_shapes:
            raise RuntimeError("Les formes relues ne correspondent pas.")

        rows = []
        all_ok = True
        payload_total = 0
        records_total = 0

        for idx, item in enumerate(encoded_frames):

            payload, ranges, read_record_bytes = reader.next_frame()

            expected_record_bytes = record_sizes[idx]

            if read_record_bytes != expected_record_bytes:
                raise RuntimeError(
                    f"Taille d'enregistrement incorrecte "
                    f"a l'image {idx}."
                )

            if len(payload) != len(item["payload"]):
                raise RuntimeError(
                    f"Taille du payload incorrecte a l'image {idx}."
                )

            if ranges != item["ranges"]:
                raise RuntimeError(
                    f"Ranges differents apres relecture, image {idx}."
                )

            expected_type = "I" if idx % read_header.gop == 0 else "P"

            # Le type est implicite dans le GOP du conteneur.
            if expected_type != item["type"]:
                raise RuntimeError(
                    f"Type incoherent dans le conteneur a l'image {idx}."
                )

            decoded = dec.decode_frame(
                payload=payload,
                ranges=ranges,
                idx=idx,
                gop=read_header.gop,
                shapes=read_header.shapes,
                hw=(read_header.height, read_header.width),
                prof=None
            )

            if not isinstance(decoded, torch.Tensor):
                raise TypeError("Le decodeur doit retourner un Tensor.")

            local_rec = item["rec"]

            if tuple(decoded.shape) != tuple(local_rec.shape):
                raise RuntimeError(
                    f"Dimensions differentes a l'image {idx}: "
                    f"encodeur={tuple(local_rec.shape)}, "
                    f"decodeur={tuple(decoded.shape)}"
                )

            difference = (
                local_rec.float()
                - decoded.detach().cpu().float()
            )

            mse = float(torch.mean(difference.square()).item())
            max_abs = float(torch.max(torch.abs(difference)).item())

            psnr = (
                None if mse == 0
                else float(-10.0 * np.log10(mse))
            )

            frame_ok = mse <= 1e-10
            all_ok = all_ok and frame_ok

            payload_bytes = len(payload)
            record_overhead = read_record_bytes - payload_bytes

            payload_total += payload_bytes
            records_total += read_record_bytes

            row = {
                "index": idx,
                "filename": item["path"].name,
                "frame_type": expected_type,
                "payload_bytes": payload_bytes,
                "payload_bits": payload_bytes * 8,
                "ranges_count": len(ranges),
                "record_overhead_bytes": record_overhead,
                "record_bytes": read_record_bytes,
                "payload_bpp": 8.0 * payload_bytes / (width * height),
                "record_bpp": 8.0 * read_record_bytes / (width * height),
                "encoder_decoder_mse": mse,
                "encoder_decoder_psnr_db": psnr,
                "max_abs_difference": max_abs,
                "identity_check_pass": frame_ok
            }

            rows.append(row)

            print(
                f"\nLecture [{idx + 1}/{len(encoded_frames)}] "
                f"{item['path'].name}"
            )
            print(
                f"  Type={expected_type} | "
                f"Payload={payload_bytes} octets | "
                f"Record={read_record_bytes} octets"
            )
            print(
                f"  MSE={mse:.12g} | "
                f"Diff max={max_abs:.12g} | "
                f"{'OK' if frame_ok else 'A EXAMINER'}"
            )

        final_position = reader.f.tell()

    finally:
        reader.close()

    # --------------------------------------------------
    # 6. Verification globale du fichier
    # --------------------------------------------------

    header_bytes = write_info["header_bytes"]
    frames_bytes = write_info["frames_bytes"]
    total_bytes = write_info["total_bytes"]

    if final_position != actual_file_bytes:
        raise RuntimeError(
            "Le lecteur n'a pas consomme exactement tout le fichier."
        )

    if records_total != frames_bytes:
        raise RuntimeError(
            "La somme des enregistrements relus est incorrecte."
        )

    if payload_total + sum(
        row["record_overhead_bytes"] for row in rows
    ) != frames_bytes:
        raise RuntimeError(
            "La partition des octets des enregistrements est incorrecte."
        )

    if header_bytes + frames_bytes != total_bytes:
        raise RuntimeError(
            "La partition en-tete + enregistrements est incorrecte."
        )

    if total_bytes != actual_file_bytes:
        raise RuntimeError("La taille totale du fichier est incorrecte.")

    pixels_total = len(encoded_frames) * width * height

    payload_bpp_sequence = 8.0 * payload_total / pixels_total
    container_bpp_sequence = 8.0 * total_bytes / pixels_total

    container_overhead = total_bytes - payload_total

    # --------------------------------------------------
    # 7. Export CSV et JSON
    # --------------------------------------------------

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        fieldnames = list(rows[0].keys())
        csv_writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )
        csv_writer.writeheader()
        csv_writer.writerows(rows)

    summary = {
        "test": "BaseLayerCodec I/P VCMB container validation",
        "is_full_experiment": False,
        "energy_measured": False,
        "num_frames": len(encoded_frames),
        "gop": args.gop,
        "width": width,
        "height": height,
        "device": str(device),
        "checkpoint": str(checkpoint),
        "ckpt_id": args.ckpt_id,
        "frame_types": [item["type"] for item in encoded_frames],
        "container_format": "VCMB",
        "bitstream_file": str(bitstream_path),
        "payload_total_bytes": payload_total,
        "record_overhead_total_bytes": frames_bytes - payload_total,
        "records_total_bytes": frames_bytes,
        "header_bytes": header_bytes,
        "container_overhead_total_bytes": container_overhead,
        "file_total_bytes": total_bytes,
        "file_size_bytes_on_disk": actual_file_bytes,
        "payload_bpp_sequence": payload_bpp_sequence,
        "container_bpp_sequence": container_bpp_sequence,
        "header_partition_exact": header_bytes + frames_bytes == total_bytes,
        "reader_consumed_entire_file": final_position == actual_file_bytes,
        "records_partition_exact": records_total == frames_bytes,
        "encoder_decoder_identity_all_frames": all_ok,
        "all_checks_pass": (
            all_ok
            and header_bytes + frames_bytes == total_bytes
            and final_position == actual_file_bytes
            and records_total == frames_bytes
        ),
        "csv_file": str(csv_path),
        "json_file": str(json_path)
    }

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    # --------------------------------------------------
    # 8. Resume terminal
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("RESUME DU CONTENEUR")
    print("=" * 70)
    print(f"Payload total              : {payload_total} octets")
    print(f"Overhead des records       : {frames_bytes - payload_total} octets")
    print(f"Enregistrements            : {frames_bytes} octets")
    print(f"En-tete                    : {header_bytes} octets")
    print(f"Overhead total conteneur   : {container_overhead} octets")
    print(f"Fichier VCMB complet       : {total_bytes} octets")
    print(f"Payload bpp                : {payload_bpp_sequence:.8f}")
    print(f"Conteneur complet bpp      : {container_bpp_sequence:.8f}")
    print(f"Relecture complete         : {final_position == actual_file_bytes}")
    print(f"Identite encodeur/decodeur : {all_ok}")
    print(f"Tous les controles passent: {summary['all_checks_pass']}")

    print("\nFichiers generes :")
    print(" -", bitstream_path)
    print(" -", csv_path)
    print(" -", json_path)

    if not summary["all_checks_pass"]:
        raise RuntimeError(
            "Le test du conteneur a echoue. Examiner les resultats."
        )


if __name__ == "__main__":
    main()
