
from pathlib import Path
import re

target = Path("experiment3_frame_components_v61_integrated.py")
text = target.read_text(encoding="utf-8")

def once(old, new, label):
    global text
    count = text.count(old)
    if count != 1:
        raise RuntimeError(
            f"{label}: occurrences trouvees = {count}, attendu = 1"
        )
    text = text.replace(old, new, 1)


# 1. Ajouter les attributs YOLO dans __init__
once(
'''        self.sink_comp = CsvSink(out_dir / "component_time_energy.csv")
        self.type_check = defaultdict(int)''',
'''        self.sink_comp = CsvSink(out_dir / "component_time_energy.csv")
        self.sink_yolo = CsvSink(out_dir / "metrics" / "yolo_energy_measurements.csv")
        self.yolo_model = None
        self.yolo_enabled = False
        self.yolo_error = None
        self.yolo_letterbox = None
        self.yolo_nms = None
        self.yolo_torch = None
        self.yolo_np = None
        self.yolo_image = None
        self.yolo_weights = None
        self.type_check = defaultdict(int)''',
"attributs YOLO"
)


# 2. Ajouter les methodes YOLO avant type_check_summary
methods = r'''
    def init_yolo(self):
        """Charge YOLOv5s et effectue son warm-up hors mesure EMI."""
        try:
            import sys
            import torch
            import numpy as np
            from PIL import Image

            root = Path(__file__).resolve().parent
            weights = root / "yolov5s.pt"

            if not weights.is_file():
                raise FileNotFoundError(f"Poids YOLO absents : {weights}")

            root_s = str(root)
            if root_s not in sys.path:
                sys.path.insert(0, root_s)

            from models.common import DetectMultiBackend
            from utils.augmentations import letterbox
            from utils.general import non_max_suppression

            self.yolo_torch = torch
            self.yolo_np = np
            self.yolo_image = Image
            self.yolo_letterbox = letterbox
            self.yolo_nms = non_max_suppression
            self.yolo_weights = str(weights)

            self.yolo_model = DetectMultiBackend(
                weights=str(weights),
                device=torch.device("cpu"),
                dnn=False,
                fp16=False
            )
            self.yolo_model.eval()

            # Warm-up hors mesure energetique
            dummy = torch.zeros((1, 3, 640, 640), dtype=torch.float32)
            with torch.inference_mode():
                pred = self.yolo_model(dummy)
                if isinstance(pred, (tuple, list)):
                    pred = pred[0]
                non_max_suppression(
                    pred, 0.25, 0.45, classes=[0, 2]
                )

            self.yolo_enabled = True
            log(f"YOLOv5s charge : {weights.name} (CPU), warm-up termine hors mesure")

        except Exception as exc:
            self.yolo_model = None
            self.yolo_enabled = False
            self.yolo_error = repr(exc)
            self.warn(f"YOLO desactive : {self.yolo_error}. Le codec VCM continuera.")

    def _measure_yolo_mode(self, rep, mode, paths):
        """Mesure l'inference YOLO seule, preprocessing exclu de la fenetre EMI."""
        a = self.a
        row = {
            "config_id": a.config_id,
            "checkpoint": a.checkpoint_name,
            "gop": a.gop,
            "resolution": f"{self.W}x{self.H}",
            "repeat": rep,
            "mode": mode,
            "n_images": len(paths),
            "detections": None,
            "duration_s": float("nan"),
            "dt_perf_s": float("nan"),
            "dt_emi_s": float("nan"),
            "energy_cpu_pkg_gross_j": float("nan"),
            "power_avg_w": float("nan"),
            "energy_channel": str(self.energy_reader.pkg_channel),
            "energy_origin": str(self.energy_reader.origin),
            "weights": str(self.yolo_weights or ""),
            "image_size": 640,
            "conf_thres": 0.25,
            "iou_thres": 0.45,
            "classes": "0,2",
            "preprocess_s": float("nan"),
            "valid": False,
            "status": "DISABLED",
            "flags": "",
            "error": self.yolo_error or "",
        }

        if not self.yolo_enabled:
            self.sink_yolo.append([row])
            return row

        try:
            torch = self.yolo_torch
            np = self.yolo_np
            tensors = []

            t_pre = time.perf_counter()
            for path in paths:
                with self.yolo_image.open(path) as im:
                    image = np.asarray(im.convert("RGB"))

                boxed, _, _ = self.yolo_letterbox(
                    image, new_shape=(640, 640), auto=False
                )
                tensor = (
                    torch.from_numpy(np.ascontiguousarray(boxed))
                    .permute(2, 0, 1)
                    .contiguous()
                    .float()
                    .unsqueeze(0) / 255.0
                )
                tensors.append(tensor)

            row["preprocess_s"] = time.perf_counter() - t_pre

            # La fenetre energetique commence apres le preprocessing.
            before = self.energy_reader.snapshot()
            t0 = time.perf_counter()

            detections_total = 0
            with torch.inference_mode():
                for tensor in tensors:
                    prediction = self.yolo_model(tensor)
                    if isinstance(prediction, (tuple, list)):
                        prediction = prediction[0]

                    detections = self.yolo_nms(
                        prediction, 0.25, 0.45, classes=[0, 2]
                    )[0]

                    if detections is not None:
                        detections_total += int(detections.shape[0])

            wall_s = time.perf_counter() - t0
            after = self.energy_reader.snapshot()

            delta = self.M["E"].delta(
                before, after, self.energy_reader.pkg_channel
            )

            row.update({
                "detections": detections_total,
                "duration_s": wall_s,
                "dt_perf_s": delta.dt_perf_s,
                "dt_emi_s": delta.dt_emi_s,
                "energy_cpu_pkg_gross_j": delta.e_pkg_j,
                "power_avg_w": delta.p_avg_w,
                "valid": bool(delta.ok),
                "status": "OK" if delta.ok else "INVALID",
                "flags": ";".join(delta.flags),
                "error": "" if delta.ok else "Compteur EMI invalide",
            })

        except Exception as exc:
            row.update({
                "valid": False,
                "status": "ERROR",
                "error": repr(exc),
            })

        self.sink_yolo.append([row])

        energy = row["energy_cpu_pkg_gross_j"]
        if row["valid"]:
            log(
                f"YOLO {mode} r{rep + 1}: "
                f"{row['n_images']} images | "
                f"{row['duration_s']:.2f} s | "
                f"{energy:.4f} J CPU Package"
            )
        else:
            log(f"[YOLO {mode}] {row['status']} : {row['error']}")

        return row

    def measure_yolo(self, rep, rec_dir):
        """Mesure les images originales et reconstruites separement."""
        a = self.a
        tbp = self.M["tbp"]

        original_paths = [
            tbp._frame_path(
                a.inp_path, a.prefix, a.start_index + i
            )
            for i in range(a.no_frames)
        ]

        reconstructed_paths = [
            tbp._frame_path(
                str(rec_dir), a.prefix, a.start_index + i
            )
            for i in range(a.no_frames)
        ]

        self._measure_yolo_mode(rep, "original", original_paths)
        self._measure_yolo_mode(rep, "reconstructed", reconstructed_paths)

'''

once(
    '    def type_check_summary(self):',
    methods + '    def type_check_summary(self):',
    "methodes YOLO"
)


# 3. Remplacer le deuxieme init_codecs duplique par init_yolo
pattern = (
    r'(?ms)^        # ---- Initialisation[^\n]*\n'
    r'        exp\.init_codecs\(\)[^\n]*\n'
    r'        meta\["codec_runtime"\] = \{.*?^        \}\n\n'
    r'(?=        backend = exp\.energy_reader\.backend)'
)

text, count = re.subn(pattern, '        exp.init_yolo()\n\n', text)

if count != 1:
    raise RuntimeError(
        f"Bloc init_codecs duplique : remplacements = {count}, attendu = 1"
    )


# 4. Appeler YOLO apres le profilage VCM
once(
'''        info["bitstream_path"] = bs_path
        info["rec_dir"] = str(rec_dir)

        return info''',
'''        info["bitstream_path"] = bs_path
        info["rec_dir"] = str(rec_dir)

        # YOLO apres le profilage VCM : fenetres EMI independantes.
        self.measure_yolo(rep, rec_dir)

        return info''',
"appel YOLO en fin de repetition"
)


# Ecriture seulement apres validation de tous les blocs
target.write_text(text, encoding="utf-8")

print("PATCH YOLO APPLIQUE.")
print("Fichier modifie :", target)
print("CSV prevu : metrics/yolo_energy_measurements.csv")

