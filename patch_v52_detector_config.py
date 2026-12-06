from pathlib import Path

yaml_path = Path("experiment_config_v52_8frames_8repeats.yaml")
config_path = Path("exp_config_v51.py")

yaml_text = yaml_path.read_text(encoding="utf-8-sig")
config_text = config_path.read_text(encoding="utf-8-sig")

def replace_once(text, old, new, label):
    count = text.count(old)
    if count != 1:
        raise RuntimeError(
            f"{label}: extrait trouvé {count} fois au lieu d'une seule. "
            "Aucun fichier n'a encore été modifié."
        )
    return text.replace(old, new, 1)

old_detector = """  detector:
    name: yolo
    weights: null
    conf_threshold: 0.25
    iou_threshold: 0.45
    imgsz: null
    classes: null
    device: cpu"""

new_detector = """  detector:
    name: yolo
    weights: yolov5s.pt
    conf_threshold: 0.25
    iou_threshold: 0.45
    imgsz: 640
    classes: [0, 2]
    device: cpu"""

new_yaml = replace_once(
    yaml_text, old_detector, new_detector, "Bloc detector YAML"
)

old_head = (
    '    E, M, C = R["energy"], R["measurement"], R["codec"]\n'
    '    a = argparse.Namespace('
)
new_head = (
    '    E, M, C = R["energy"], R["measurement"], R["codec"]\n'
    '    D = R["detector"]\n'
    '    detector_weights = Path(D["weights"])\n'
    '    if not detector_weights.is_absolute():\n'
    '        detector_weights = Path(R["paths"]["project_root"]) / detector_weights\n'
    '    a = argparse.Namespace('
)
new_config = replace_once(
    config_text, old_head, new_head, "Début de to_namespace"
)

old_tail = (
    '        height=R["H"], width=R["W"], config_id=R["id"], '
    'fps=R["fps"], fps_assumed=R["fps_assumed"])'
)
new_tail = (
    '        height=R["H"], width=R["W"], config_id=R["id"], '
    'fps=R["fps"], fps_assumed=R["fps_assumed"],\n'
    '        detector=dict(D), detector_weights_path=str(detector_weights.resolve()))'
)
new_config = replace_once(
    new_config, old_tail, new_tail, "Fin de to_namespace"
)

old_return = (
    '    return [f"{n}: moteur={x!r} != YAML={y!r}" '
    'for n, x, y in pairs if x != y]'
)
new_return = (
    '    D = R["detector"]\n'
    '    expected_weights = Path(D["weights"])\n'
    '    if not expected_weights.is_absolute():\n'
    '        expected_weights = Path(R["paths"]["project_root"]) / expected_weights\n'
    '    pairs.extend([\n'
    '        ("detector", a.detector, dict(D)),\n'
    '        ("detector_weights_path", a.detector_weights_path, str(expected_weights.resolve())),\n'
    '    ])\n'
    '    return [f"{n}: moteur={x!r} != YAML={y!r}" '
    'for n, x, y in pairs if x != y]'
)
new_config = replace_once(
    new_config, old_return, new_return, "Contrôle namespace_consistency"
)

# Écriture seulement après validation de toutes les substitutions.
yaml_path.write_text(new_yaml, encoding="utf-8")
config_path.write_text(new_config, encoding="utf-8")

print("[OK] YAML : paramètres YOLO explicites.")
print("[OK] to_namespace : paramètres YOLO transmis au moteur.")
print("[OK] namespace_consistency : paramètres YOLO contrôlés.")
