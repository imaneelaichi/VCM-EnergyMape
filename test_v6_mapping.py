# -*- coding: utf-8 -*-
"""
test_v6_mapping.py -- VÉRIFICATION STATIQUE de la table composants <-> codec réel.

Analyse (AST) les fichiers RÉELS `base_codec.py` et `entropy_codec.py` SANS les exécuter (ni torch, ni codec) et vérifie que
l'ensemble des noms de stages et d'accumulateurs (`prof.add`) EXÉCUTABLES par l'encodeur et par le décodeur est EXACTEMENT
celui de `v6_encoder_profiler.ENCODER_MAPPING` / `v6_decoder_profiler.DECODER_MAPPING` :
  * aucun stage du code sans composant (rien d'oublié) ;
  * aucun composant de la table sans stage dans le code (aucun composant FICTIF).
Si le codec change, ce test échoue et dit quoi corriger.

Les fichiers sont cherchés dans : $VCM_SRC_DIR, le dossier du test, son dossier parent. Sinon le test est IGNORÉ (skip) avec un message.
Lancer :  python -m unittest test_v6_mapping -v
"""
import ast
import os
import re
import unittest
from typing import Dict, List, Optional, Set, Tuple

from v6_decoder_profiler import DECODER_MAPPING
from v6_encoder_profiler import ENCODER_MAPPING

HERE = os.path.dirname(os.path.abspath(__file__))


def find_source(name: str) -> Optional[str]:
    for d in (os.environ.get("VCM_SRC_DIR"), HERE, os.path.dirname(HERE)):
        if d and os.path.exists(os.path.join(d, name)):
            return os.path.join(d, name)
    return None


def template(node) -> Optional[str]:
    """Constante ou f-string -> gabarit où chaque champ formaté devient {nom}."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        out = ""
        for v in node.values:
            if isinstance(v, ast.Constant):
                out += str(v.value)
            elif isinstance(v, ast.FormattedValue):
                out += "{" + ast.unparse(v.value) + "}"
            else:
                return None
        return out
    return None


class Scan(ast.NodeVisitor):
    def __init__(self):
        self.func: List[str] = []
        self.stage_calls: List[Tuple[str, str]] = []          # (fonction englobante, gabarit)
        self.add_calls: List[Tuple[str, str]] = []
        self.calls: List[Tuple[str, str, List[ast.expr]]] = []   # (fonction englobante, appelé, arguments)

    def visit_FunctionDef(self, node):
        self.func.append(node.name)
        self.generic_visit(node)
        self.func.pop()

    def visit_Call(self, node):
        f = node.func
        cur = self.func[-1] if self.func else "<module>"
        name = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else None)
        if name == "_stage" and len(node.args) >= 2:
            t = template(node.args[1])
            if t is not None:
                self.stage_calls.append((cur, t))
        elif name == "add" and isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "prof" and node.args:
            t = template(node.args[0])
            if t is not None:
                self.add_calls.append((cur, t))
        if name:
            self.calls.append((cur, name, list(node.args) + [k.value for k in node.keywords]))
        self.generic_visit(node)


def scan(path: str) -> Scan:
    with open(path, encoding="utf-8") as fh:
        s = Scan()
        s.visit(ast.parse(fh.read()))
    return s


ENC_BASE = {"encode_frame", "_enc_hp", "_enc_tp"}
DEC_BASE = {"decode_frame", "_dec_hp", "_dec_tp"}
SHARED_BASE = {"_motion_compensation"}
ENC_ENTROPY = {"encode_factorized", "encode_gaussian", "encode_context_gmm"}
DEC_ENTROPY = {"decode_factorized", "decode_gaussian", "decode_context_gmm"}


def code_names(base: Scan, ent: Scan) -> Dict[str, Dict[str, Set[str]]]:
    """Noms de stages et d'accumulateurs réellement exécutables, par direction, avec les gabarits résolus."""
    out = {d: {"stages": set(), "virtual": set()} for d in ("enc", "dec")}
    helper_tags = {"enc": set(), "dec": set()}
    for cur, callee, args in base.calls:
        fam = "enc" if callee in ("_enc_hp", "_enc_tp") else "dec" if callee in ("_dec_hp", "_dec_tp") else None
        if fam:
            for a in args:
                if isinstance(a, ast.Constant) and isinstance(a.value, str) and re.fullmatch(r"[A-Z]", a.value):
                    helper_tags[fam].add(a.value)
    # stages / adds directement dans base_codec
    for cur, t in base.stage_calls:
        dirs = ["enc"] if cur in ENC_BASE else ["dec"] if cur in DEC_BASE else ["enc", "dec"] if cur in SHARED_BASE else []
        for d in dirs:
            if "{" in t:
                for tag in helper_tags[d]:
                    out[d]["stages"].add(t.replace("{tag}", tag))
            else:
                out[d]["stages"].add(t)
    # stages / adds des fonctions entropiques, résolus par les tags passés par base_codec
    for cur, callee, args in base.calls:
        if callee in ENC_ENTROPY | DEC_ENTROPY:
            d = "enc" if callee in ENC_ENTROPY else "dec"
            fam_dir = "enc" if cur in ENC_BASE else "dec" if cur in DEC_BASE else None
            prefixes: Set[str] = set()
            for a in args:
                t = template(a)
                if t and re.search(r"_(z|y)$", t):
                    if "{" in t:
                        prefixes |= {t.replace("{tag}", tag) for tag in helper_tags[fam_dir or d]}
                    else:
                        prefixes.add(t)
            for fn, t in ent.stage_calls:
                if fn == callee:
                    out[d]["stages"] |= {t.replace("{tag}", p) for p in prefixes}
            for fn, t in ent.add_calls:
                if fn == callee:
                    out[d]["virtual"] |= {t.replace("{tag}", p) for p in prefixes}
    return out


@unittest.skipUnless(find_source("base_codec.py") and find_source("entropy_codec.py"),
                     "base_codec.py / entropy_codec.py introuvables (définir VCM_SRC_DIR ou lancer depuis svc_code)")
class TestMappingAgainstRealCode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = scan(find_source("base_codec.py"))
        cls.ent = scan(find_source("entropy_codec.py"))
        cls.names = code_names(cls.base, cls.ent)

    def test_scan_found_something(self):
        for d in ("enc", "dec"):
            self.assertGreater(len(self.names[d]["stages"]), 15, d)
            self.assertGreater(len(self.names[d]["virtual"]), 3, d)

    def _compare(self, direction, mapping):
        code_stages = self.names[direction]["stages"]
        mapped_stages = set(mapping.stages)
        self.assertEqual(code_stages - mapped_stages, set(),
                         f"[{direction}] stages du code SANS composant dans la table : {sorted(code_stages - mapped_stages)}")
        self.assertEqual(mapped_stages - code_stages, set(),
                         f"[{direction}] composants FICTIFS (absents du code) : {sorted(mapped_stages - code_stages)}")
        code_virtual = self.names[direction]["virtual"]
        mapped_virtual = {a for b in mapping.blocks for _, a in b.subops}
        self.assertEqual(code_virtual - mapped_virtual, set(),
                         f"[{direction}] accumulateurs du code SANS sous-opération : {sorted(code_virtual - mapped_virtual)}")
        self.assertEqual(mapped_virtual - code_virtual, set(),
                         f"[{direction}] sous-opérations FICTIVES : {sorted(mapped_virtual - code_virtual)}")

    def test_encoder_mapping_equals_code(self):
        self._compare("enc", ENCODER_MAPPING)

    def test_decoder_mapping_equals_code(self):
        self._compare("dec", DECODER_MAPPING)

    def test_structure_assumptions_still_hold(self):
        """Hypothèses d'architecture utilisées par la table : si le codec change, ce test le signale."""
        funcs = {c for c, _ in self.base.stage_calls} | {c for c, _, _ in self.base.calls}
        for f in ("encode_frame", "decode_frame", "_enc_hp", "_enc_tp", "_dec_hp", "_dec_tp", "_motion_compensation"):
            self.assertIn(f, funcs, f)
        enc_tags = {a.value for _, callee, args in self.base.calls if callee in ("_enc_hp", "_enc_tp")
                    for a in args if isinstance(a, ast.Constant) and isinstance(a.value, str) and re.fullmatch(r"[A-Z]", a.value)}
        self.assertEqual(enc_tags, {"M", "R"})
        # l'image I utilise le chemin « contexte », les images P le chemin « gaussien »
        ctx_callers = {c for c, callee, _ in self.base.calls if callee in ("encode_context_gmm", "decode_context_gmm")}
        gau_callers = {c for c, callee, _ in self.base.calls if callee in ("encode_gaussian", "decode_gaussian")}
        self.assertEqual(ctx_callers, {"encode_frame", "decode_frame"})
        self.assertEqual(gau_callers, {"_enc_hp", "_enc_tp", "_dec_hp", "_dec_tp"})

    def test_no_residual_computation_stage_in_code(self):
        all_names = set().union(*(self.names[d]["stages"] for d in ("enc", "dec")))
        self.assertFalse([n for n in all_names if "residual_comput" in n or "calc_res" in n])

    def test_decoder_has_no_motion_estimation(self):
        self.assertNotIn("motion_estimation", self.names["dec"]["stages"])
        self.assertIn("motion_estimation", self.names["enc"]["stages"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
