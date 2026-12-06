from pathlib import Path
import re

p = Path("experiment3_frame_components_v61_integrated.py")
s = p.read_text(encoding="utf-8-sig")
original = s

def require_count(text, old, expected, label):
    n = text.count(old)
    if n != expected:
        raise RuntimeError(
            f"{label}: trouvé {n} fois, attendu {expected}. "
            "Aucune modification n'a été écrite."
        )

# 1. Conserver en mémoire les mesures YOLO produites.
old = "        self.yolo_error = None\n"
require_count(s, old, 1, "Initialisation yolo_error")
s = s.replace(old, old + "        self.yolo_rows = []\n", 1)

# 2. Remplacer intégralement init_yolo.
start = s.index("    def init_yolo(self):")
end = s.index("    def _measure_yolo_mode(self, rep, mode, paths):", start)

new_init = '''    def init_yolo(self):
        """Charge YOLO avec les parametres YAML ; echec bloquant."""
        try:
            import sys
            import torch
            import numpy as np
            from PIL import Image

            cfg = self.a.detector
            weights = Path(self.a.detector_weights_path)
            imgsz = int(cfg["imgsz"])
            conf = float(cfg["conf_threshold"])
            iou = float(cfg["iou_threshold"])
            classes = cfg.get("classes")
            device_name = str(cfg.get("device", "cpu"))

            if cfg.get("name") != "yolo":
                raise ValueError(
                    f"Detecteur non pris en charge : {cfg.get('name')!r}"
                )
            if not weights.is_file():
                raise FileNotFoundError(f"Poids YOLO absents : {weights}")
            if imgsz <= 0:
                raise ValueError(f"imgsz invalide : {imgsz}")
            if not (0.0 < conf < 1.0 and 0.0 < iou < 1.0):
                raise ValueError(
                    f"Seuils YOLO invalides : conf={conf}, iou={iou}"
                )

            root = Path(__file__).resolve().parent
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
            self.yolo_weights = str(weights.resolve())
            self.yolo_imgsz = imgsz
            self.yolo_conf = conf
            self.yolo_iou = iou
            self.yolo_classes = classes
            self.yolo_device = device_name

            device = torch.device(device_name)
            self.yolo_model = DetectMultiBackend(
                weights=str(weights),
                device=device,
                dnn=False,
                fp16=False
            )
            self.yolo_model.eval()

            # Warm-up hors mesure energetique.
            dummy = torch.zeros(
                (1, 3, imgsz, imgsz), dtype=torch.float32, device=device
            )
            with torch.inference_mode():
                pred = self.yolo_model(dummy)
                if isinstance(pred, (tuple, list)):
                    pred = pred[0]
                non_max_suppression(
                    pred, conf, iou, classes=classes
                )

            self.yolo_enabled = True
            log(
                f"YOLO charge : {weights.name} ({device_name}), "
                f"imgsz={imgsz}, conf={conf}, iou={iou}, "
                f"classes={classes}; warm-up hors mesure"
            )

        except Exception as exc:
            self.yolo_model = None
            self.yolo_enabled = False
            self.yolo_error = repr(exc)
            raise RuntimeError(
                f"Initialisation YOLO obligatoire impossible : {self.yolo_error}"
            ) from exc

'''
s = s[:start] + new_init + s[end:]

# 3. Adapter les parametres et le pretraitement dans _measure_yolo_mode.
start = s.index("    def _measure_yolo_mode(self, rep, mode, paths):")
end = s.index("    def measure_yolo(self, rep, rec_dir):", start)
part = s[start:end]

replacements = [
    (
        '            "image_size": 640,',
        '            "image_size": int(getattr(self, "yolo_imgsz", self.a.detector["imgsz"])),'
    ),
    (
        '            "conf_thres": 0.25,',
        '            "conf_thres": float(self.a.detector["conf_threshold"]),'
    ),
    (
        '            "iou_thres": 0.45,',
        '            "iou_thres": float(self.a.detector["iou_threshold"]),'
    ),
    (
        '            "classes": "0,2",',
        '            "classes": (",".join(map(str, self.a.detector.get("classes"))) '
        'if self.a.detector.get("classes") is not None else "all"),'
    ),
    (
        '                    image, new_shape=(640, 640), auto=False',
        '                    image, new_shape=(self.yolo_imgsz, self.yolo_imgsz), auto=False'
    ),
    (
        '                        prediction, 0.25, 0.45, classes=[0, 2]',
        '                        prediction, self.yolo_conf, self.yolo_iou, '
        'classes=self.yolo_classes'
    ),
]
for old, new in replacements:
    require_count(part, old, 1, "Parametre _measure_yolo_mode: " + old[:45])
    part = part.replace(old, new, 1)

# Chaque ligne YOLO est conservée en mémoire pour validate().
append_old = "            self.sink_yolo.append([row])"
require_count(part, append_old, 1, "Branche YOLO desactivee")
part = part.replace(
    append_old,
    "            self.sink_yolo.append([row])\n"
    "            self.yolo_rows.append(row)",
    1
)
append_old = "\n        self.sink_yolo.append([row])"
require_count(part, append_old, 1, "Ecriture YOLO normale")
part = part.replace(
    append_old,
    "\n        self.sink_yolo.append([row])\n"
    "        self.yolo_rows.append(row)",
    1
)
s = s[:start] + part + s[end:]

# 4. Remplacer measure_yolo pour verifier les deux fenetres.
start = s.index("    def measure_yolo(self, rep, rec_dir):")
end = s.index("    def type_check_summary(self):", start)

new_measure = '''    def measure_yolo(self, rep, rec_dir):
        """Mesure les originaux et reconstructions ; toute erreur invalide la repetition."""
        a = self.a
        tbp = self.M["tbp"]

        original_paths = [
            tbp._frame_path(a.inp_path, a.prefix, a.start_index + i)
            for i in range(a.no_frames)
        ]
        reconstructed_paths = [
            tbp._frame_path(str(rec_dir), a.prefix, a.start_index + i)
            for i in range(a.no_frames)
        ]

        rows = [
            self._measure_yolo_mode(rep, "original", original_paths),
            self._measure_yolo_mode(rep, "reconstructed", reconstructed_paths),
        ]

        errors = []
        expected_modes = ("original", "reconstructed")
        for row, expected_mode in zip(rows, expected_modes):
            energy = row.get("energy_cpu_pkg_gross_j")
            duration = row.get("duration_s")
            if row.get("mode") != expected_mode:
                errors.append(f"mode attendu {expected_mode}, obtenu {row.get('mode')}")
            if row.get("status") != "OK" or row.get("valid") is not True:
                errors.append(
                    f"{expected_mode}: status={row.get('status')}, "
                    f"error={row.get('error')}"
                )
            if not isnum(energy) or float(energy) <= 0:
                errors.append(f"{expected_mode}: energie CPU Package invalide ({energy})")
            if not isnum(duration) or float(duration) <= 0:
                errors.append(f"{expected_mode}: duree invalide ({duration})")
            if row.get("n_images") != a.no_frames:
                errors.append(
                    f"{expected_mode}: {row.get('n_images')} images "
                    f"au lieu de {a.no_frames}"
                )

        if errors:
            raise RuntimeError("Mesure YOLO invalide : " + " ; ".join(errors))

'''
s = s[:start] + new_measure + s[end:]

# 5. Ajouter le controle YOLO dans validate avant le calcul de ok.
validation_marker = "        ok = not errs\n"
require_count(s, validation_marker, 1, "Fin de validation")

validation_code = '''        # Deux fenetres YOLO obligatoires par repetition.
        yolo_rep = [r for r in self.yolo_rows if r.get("repeat") == rep]
        yolo_by_mode = {r.get("mode"): r for r in yolo_rep}
        yolo_ok = (
            len(yolo_rep) == 2
            and set(yolo_by_mode) == {"original", "reconstructed"}
        )
        for mode in ("original", "reconstructed"):
            row = yolo_by_mode.get(mode)
            if row is None:
                yolo_ok = False
                errs.append(f"mesure YOLO absente : {mode}")
                continue
            if row.get("status") != "OK" or row.get("valid") is not True:
                yolo_ok = False
                errs.append(
                    f"mesure YOLO invalide ({mode}) : "
                    f"{row.get('status')} / {row.get('error')}"
                )
            if row.get("n_images") != n:
                yolo_ok = False
                errs.append(
                    f"mesure YOLO {mode} : {row.get('n_images')} images != {n}"
                )
            if (
                not isnum(row.get("energy_cpu_pkg_gross_j"))
                or float(row["energy_cpu_pkg_gross_j"]) <= 0
            ):
                yolo_ok = False
                errs.append(f"energie YOLO CPU Package invalide ({mode})")
            if not isnum(row.get("duration_s")) or float(row["duration_s"]) <= 0:
                yolo_ok = False
                errs.append(f"duree YOLO invalide ({mode})")

        checks["yolo"] = {
            "valid": bool(yolo_ok),
            "n_rows": len(yolo_rep),
            "modes": sorted(str(r.get("mode")) for r in yolo_rep),
        }

'''
s = s.replace(validation_marker, validation_code + validation_marker, 1)

# 6. Metadonnees : ne plus declarer YOLO comme non mesure.
pattern = r'(?m)^([ \t]*)"yolo":.*,$'
matches = list(re.finditer(pattern, s))
if len(matches) != 1:
    raise RuntimeError(
        f"Ligne metadata yolo trouvee {len(matches)} fois au lieu d'une. "
        "Aucune modification n'a ete ecrite."
    )
indent = matches[0].group(1)
replacement = (
    indent + '"yolo": "Inférence mesurée séparément sur images originales et reconstruites ; '
    'énergie CPU Package brute.",\n'
    + indent + '"yolo_measurement_scope": "Deux fenêtres EMI indépendantes par répétition ; '
    'inférence uniquement, prétraitement chronométré séparément hors fenêtre EMI.",'
)
s = re.sub(pattern, lambda m: replacement, s, count=1)

# 7. Enregistrer les parametres effectifs dans detector_params.json.
old_dump = (
    '    dump_json(out_dir / "detector_params.json", {"detector": trace["detector"], '
    '"hash": trace["detector_hash"]})'
)
new_dump = (
    '    dump_json(out_dir / "detector_params.json", {\n'
    '        "detector": trace["detector"],\n'
    '        "hash": trace["detector_hash"],\n'
    '        "runtime": {\n'
    '            "weights_path": a.detector_weights_path,\n'
    '            "imgsz": a.detector["imgsz"],\n'
    '            "conf_threshold": a.detector["conf_threshold"],\n'
    '            "iou_threshold": a.detector["iou_threshold"],\n'
    '            "classes": a.detector.get("classes"),\n'
    '            "device": a.detector["device"],\n'
    '        },\n'
    '    })'
)
require_count(s, old_dump, 1, "Ecriture detector_params.json")
s = s.replace(old_dump, new_dump, 1)

if s == original:
    raise RuntimeError("Aucune modification detectee.")

# Écriture atomique par fichier temporaire, après validation de toutes les opérations.
tmp = p.with_suffix(p.suffix + ".patch_tmp")
tmp.write_text(s, encoding="utf-8")
tmp.replace(p)

print("[OK] Initialisation YOLO configurable et bloquante.")
print("[OK] Parametres YAML appliques au pretraitement et a la NMS.")
print("[OK] Deux mesures YOLO conservees et verifiees.")
print("[OK] Validation des repetitions liee aux mesures YOLO.")
print("[OK] Metadonnees YOLO et detector_params.json corriges.")
