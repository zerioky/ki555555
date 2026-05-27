# -*- coding: utf-8 -*-
"""
leia_transformer_bridge.py — Organe de compréhension linguistique profonde
══════════════════════════════════════════════════════════════════════════════

Rôle dans l'architecture V20 :
    Organe cognitif SPÉCIALISÉ dans la compréhension linguistique.
    NI le cerveau absolu, NI un sous-système décoratif.

    Ce module fait UNIQUEMENT ce que ni le SemanticCortex (structurel/symbolique)
    ni le NLP pur (morphologique) ne peuvent faire :

        • Résonance sémantique vectorielle  — "ce texte ressemble à quoi ?"
        • Embeddings continus               — proximité dans l'espace sémantique
        • Continuité conversationnelle      — "on a déjà parlé de ça"
        • Associations d'idées              — au-delà du symbolique
        • Prédiction probabiliste douce     — complétion de sens
        • Reformulation                     — même sens, formes différentes

    Ce module NE FAIT PAS :
        ✗  gérer les émotions de Leia
        ✗  décider de l'identité
        ✗  orchestrer les organes
        ✗  diffuser globalement
        ✗  remplacer le workspace

API publique (limitée, stable) :
    comprendre(texte)         → Thought (objet cognitif structuré)
    embed(texte)              → np.ndarray | None
    reformuler(texte)         → str
    predire(texte)            → List[str]
    resumer(concepts, n)      → List[str]
    apprendre(texte, source)  → bool
    consolider(workspace)     → Dict
    etat()                    → Dict

Intégration (depuis leia_unified_connector.py) :
    thought = self.transformer_bridge.comprendre(user_message)
    if thought:
        self.workspace.recevoir_thought(thought)  # workspace décide de la diffusion

Objet cognitif Thought :
    Thought(
        contenu="...",          # résumé sémantique court
        emotion=0.1,            # valence sémantique du texte (-1 à 1)
        priorite=0.6,           # urgence estimée
        confiance=0.82,         # score de résonance cosinus
        source="transformer",   # origine
        concepts=["..."],       # mots porteurs de sens extraits
        fragments_proches=[...] # fragments similaires de l'index
    )

Persistance :
    leia_model/semantic_index.npz + semantic_index_textes.pkl

Dégradation silencieuse :
    Si leia_mini_transformer.py est absent ou non entraîné,
    le bridge s'initialise à vide et retourne None/[] sur toutes les méthodes.
    Leia fonctionne normalement sans lui.
"""

from __future__ import annotations

import json
import os
import pickle
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ──────────────────────────────────────────────────────────────────────────────
# 0. CHEMINS
# ──────────────────────────────────────────────────────────────────────────────

_HERE = Path(os.path.dirname(os.path.abspath(__file__)))

_MODEL_CANDIDATES = [
    _HERE / "leia_model" / "leia_model_final",
    _HERE.parent / "leia_model" / "leia_model_final",
    _HERE.parent.parent / "leia_model" / "leia_model_final",
    Path("./leia_model/leia_model_final"),
]

_DATA_CANDIDATES = [
    _HERE.parent / "data",
    _HERE.parent.parent / "data",
    _HERE / "data",
    Path("./data"),
]

_INDEX_MAX        = 2000
_COSINE_THRESHOLD = 0.32
_TOP_K            = 6

_STOPWORDS = frozenset({
    "le","la","les","de","du","des","un","une","et","en","que","qui","est","il",
    "elle","ils","elles","nous","vous","je","tu","se","sa","son","ses","ce","ces",
    "au","aux","par","sur","sous","dans","avec","pour","pas","ne","plus","ou","si",
    "mais","donc","or","ni","car","être","avoir","faire","dire","aller","voir",
    "vouloir","pouvoir","falloir","même","tout","très","aussi","comme","dont",
    "quand","alors","bien","non","oui","là","ici","leur","leurs",
    "mon","ton","notre","votre","me","te","lui","ont","avait","était",
    "sont","cette","cet","ça","on","y","ai","as","eu","été","fait",
})

# ──────────────────────────────────────────────────────────────────────────────
# 1. OBJET COGNITIF STRUCTURÉ — Thought
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Thought:
    """
    Objet cognitif produit par le TransformerBridge.

    Circule dans le pipeline sans texte brut :
        TransformerBridge → workspace.recevoir_thought(thought)
        → SemanticCortex  → workspace.ingest_structure(cs)
        → Modules aval    (Coeur, Mémoire, Soi, Initiative…)

    Champs :
        contenu          : résumé sémantique court (≤80 chars)
        emotion          : valence sémantique du texte source (-1.0 à 1.0)
        priorite         : urgence estimée [0.0–1.0]
        confiance        : score de résonance cosinus moyen [0.0–1.0]
        source           : organe producteur (toujours "transformer" ici)
        concepts         : mots porteurs de sens extraits
        fragments_proches: fragments similaires depuis l'index (texte, score)
        raw_text         : texte source (ne circule PAS au-delà du bridge)
        ts               : timestamp de création
    """
    contenu:           str
    emotion:           float              = 0.0
    priorite:          float              = 0.5
    confiance:         float              = 0.0
    source:            str                = "transformer"
    concepts:          List[str]          = field(default_factory=list)
    fragments_proches: List[Tuple[str, float]] = field(default_factory=list)
    raw_text:          str                = ""   # usage interne uniquement
    ts:                float              = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "contenu":   self.contenu[:80],
            "emotion":   round(self.emotion, 3),
            "priorite":  round(self.priorite, 3),
            "confiance": round(self.confiance, 3),
            "source":    self.source,
            "concepts":  self.concepts[:6],
            "n_fragments_proches": len(self.fragments_proches),
            "ts":        self.ts,
        }

    # Compatibilité duck-typing avec PenseeActive (pour workspace.recevoir_thought)
    @property
    def poids(self) -> float:
        return self.priorite

    @property
    def charge_emotionnelle(self) -> float:
        return self.emotion

    @property
    def urgence(self) -> float:
        return self.priorite

    @property
    def nouveaute(self) -> float:
        # Pensée nouvelle = peu de fragments proches très similaires
        if not self.fragments_proches:
            return 0.8
        best = max(s for _, s in self.fragments_proches)
        return max(0.0, 1.0 - best)


# ──────────────────────────────────────────────────────────────────────────────
# 2. IMPORTS OPTIONNELS (transformer + numpy)
# ──────────────────────────────────────────────────────────────────────────────

try:
    for _p in [_HERE, _HERE.parent, _HERE.parent.parent, Path(".")]:
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
    from leia_mini_transformer import (
        Params as _TFParams,
        LeiaTokenizer as _TFTokenizer,
        encode_sentence as _tf_encode,
        tokenize as _tf_tokenize,
        MAX_SEQ as _TF_MAX_SEQ,
    )
    _TF_AVAILABLE = True
except ImportError:
    _TF_AVAILABLE  = False
    _TFParams      = None
    _TFTokenizer   = None
    _tf_encode     = None
    _tf_tokenize   = None
    _TF_MAX_SEQ    = 64

try:
    import numpy as np
    _NP_AVAILABLE = True
except ImportError:
    _NP_AVAILABLE = False
    np = None


# ──────────────────────────────────────────────────────────────────────────────
# 3. UTILITAIRES INTERNES
# ──────────────────────────────────────────────────────────────────────────────

def _cosine(a, b) -> float:
    if not _NP_AVAILABLE:
        return 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _extraire_concepts(texte: str, n: int = 6) -> List[str]:
    """Extrait les N mots porteurs de sens depuis un texte court."""
    mots = re.findall(r"[a-zàâäéèêëïîôùûüç']+", texte.lower())
    vus: set = set()
    result: List[str] = []
    for m in mots:
        if len(m) >= 4 and m not in _STOPWORDS and m not in vus:
            vus.add(m)
            result.append(m)
        if len(result) >= n:
            break
    return result


def _trouver_model_path() -> Optional[Path]:
    for p in _MODEL_CANDIDATES:
        if Path(str(p) + ".npz").exists():
            return p
    return None


def _trouver_data_dir() -> Optional[Path]:
    for p in _DATA_CANDIDATES:
        if p.exists() and p.is_dir():
            return p
    return None


def _charger_corpus_index(data_dir: Path, max_items: int = _INDEX_MAX) -> List[str]:
    """Charge un sous-ensemble du corpus pour construire l'index sémantique."""
    textes: List[str] = []

    cm = data_dir / "causal_memory.json"
    if cm.exists():
        try:
            data = json.loads(cm.read_text(encoding="utf-8"))
            for v in data.values():
                m = re.search(r"fragment \d+:\s*(.+)", v.get("event", ""), re.DOTALL)
                if m:
                    textes.append(m.group(1).strip()[:200])
        except Exception:
            pass

    dn = data_dir / "digestion_memory_interface" / "digested_neurons.json"
    if dn.exists():
        try:
            neurons = json.loads(dn.read_text(encoding="utf-8"))
            items = neurons if isinstance(neurons, list) else list(neurons.values())
            for n in items:
                c = str(n.get("content", "") or n.get("text", "")).strip()
                if len(c) > 15:
                    textes.append(c[:200])
        except Exception:
            pass

    sp = data_dir / "semantic_plasticity_interface.json"
    if sp.exists():
        try:
            data = json.loads(sp.read_text(encoding="utf-8"))
            for word, neighbors in data.get("graph", {}).items():
                if isinstance(neighbors, dict):
                    for nb in list(neighbors)[:3]:
                        textes.append(f"{word} {nb}")
        except Exception:
            pass

    for fname in ("opinions_interface.json", "reasoning_trace_interface.json"):
        p = data_dir / fname
        if p.exists():
            try:
                _extraire_strings_recursif(
                    json.loads(p.read_text(encoding="utf-8")), textes, 3
                )
            except Exception:
                pass

    vus: set = set()
    propres: List[str] = []
    for t in textes:
        t = str(t).strip()
        cle = t[:40]
        if len(t) >= 10 and cle not in vus:
            vus.add(cle)
            propres.append(t)
        if len(propres) >= max_items:
            break
    return propres


def _extraire_strings_recursif(obj: Any, out: list, profondeur: int) -> None:
    if profondeur <= 0:
        return
    if isinstance(obj, str) and len(obj) > 10:
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            _extraire_strings_recursif(v, out, profondeur - 1)
    elif isinstance(obj, list):
        for item in obj[:100]:
            _extraire_strings_recursif(item, out, profondeur - 1)


# ──────────────────────────────────────────────────────────────────────────────
# 4. INDEX SÉMANTIQUE (inchangé — logique solide)
# ──────────────────────────────────────────────────────────────────────────────

class IndexSemantique:
    """
    Index plat de vecteurs sémantiques (O(n) cosinus, ≤ 2000 fragments sur CPU).
    Gère : construction, ajout dynamique, renforcement par consolidation, persistance.
    """

    def __init__(self):
        self.textes:  List[str] = []
        self.vecteurs = None        # np.ndarray (N, dim)
        self._poids   = None        # np.ndarray (N,)
        self._hits:   Dict[int, int] = {}
        self._pret    = False

    @property
    def pret(self) -> bool:
        return self._pret and self.vecteurs is not None and len(self.textes) > 0

    def construire(self, textes: List[str], params, tokenizer,
                   max_seq: int = 64) -> None:
        if not _NP_AVAILABLE or not textes:
            return
        vecs: list = []
        for texte in textes:
            try:
                tokens = _tf_tokenize(texte)
                if len(tokens) < 2:
                    continue
                ids = tokenizer.encode(" ".join(tokens), max_seq)
                if len(ids) < 2:
                    continue
                vec = _tf_encode(params, ids)
                vecs.append(vec)
                self.textes.append(texte)
            except Exception:
                continue
        if vecs:
            self.vecteurs = np.stack(vecs).astype(np.float32)
            self._poids   = np.ones(len(self.textes), dtype=np.float32)
            self._pret    = True

    def ajouter(self, vecteur, texte: str, dedup_seuil: float = 0.92) -> bool:
        if not _NP_AVAILABLE or not self._pret or not texte or len(texte.strip()) < 6:
            return False
        try:
            vec   = np.array(vecteur, dtype=np.float32)
            norme = float(np.linalg.norm(vec))
            if norme < 1e-9:
                return False
            normes = np.linalg.norm(self.vecteurs, axis=1)
            normes = np.where(normes < 1e-9, 1e-9, normes)
            scores = self.vecteurs @ vec / (normes * norme)
            best   = int(np.argmax(scores))
            if float(scores[best]) >= dedup_seuil:
                self.renforcer([best], facteur=1.04)
                return False
            self.vecteurs = np.vstack([self.vecteurs, vec[np.newaxis, :]])
            self.textes.append(texte.strip()[:200])
            self._poids = np.append(self._poids, 1.0)
            return True
        except Exception:
            return False

    def renforcer(self, indices: List[int], facteur: float = 1.08) -> None:
        if self._poids is None:
            return
        facteur = max(1.0, min(facteur, 1.3))
        for i in indices:
            if 0 <= i < len(self._poids):
                self._poids[i] = min(self._poids[i] * facteur, 3.0)

    def enregistrer_hit(self, indice: int) -> None:
        self._hits[indice] = self._hits.get(indice, 0) + 1

    def fragments_frequents(self, seuil_hits: int = 3,
                             n: int = 10) -> List[Tuple[int, int]]:
        candidats = [(i, h) for i, h in self._hits.items() if h >= seuil_hits]
        return sorted(candidats, key=lambda x: -x[1])[:n]

    def sauvegarder(self, chemin: Path) -> None:
        if not self.pret:
            return
        try:
            chemin.parent.mkdir(parents=True, exist_ok=True)
            save_data = {"vecteurs": self.vecteurs}
            if self._poids is not None:
                save_data["poids"] = self._poids
            np.savez_compressed(str(chemin), **save_data)
            with open(str(chemin) + "_textes.pkl", "wb") as f:
                pickle.dump({"textes": self.textes, "hits": self._hits}, f)
        except Exception:
            pass

    def charger(self, chemin: Path) -> bool:
        if not _NP_AVAILABLE:
            return False
        npz = Path(str(chemin) + ".npz")
        pkl = Path(str(chemin) + "_textes.pkl")
        if not npz.exists() or not pkl.exists():
            return False
        try:
            data         = np.load(str(npz))
            self.vecteurs = data["vecteurs"]
            self._poids   = (data["poids"].copy() if "poids" in data
                             else np.ones(len(self.vecteurs), dtype=np.float32))
            saved         = pickle.loads(open(str(pkl), "rb").read())
            if isinstance(saved, dict):
                self.textes = saved.get("textes", [])
                self._hits  = saved.get("hits", {})
            else:
                self.textes = saved
                self._hits  = {}
            self._pret = len(self.textes) > 0
            return self._pret
        except Exception:
            return False

    def chercher(self, vecteur_requete, top_k: int = _TOP_K,
                 seuil: float = _COSINE_THRESHOLD) -> List[Tuple[str, float]]:
        if not self.pret or not _NP_AVAILABLE:
            return []
        try:
            norme_q = float(np.linalg.norm(vecteur_requete))
            if norme_q < 1e-9:
                return []
            normes     = np.linalg.norm(self.vecteurs, axis=1)
            normes     = np.where(normes < 1e-9, 1e-9, normes)
            raw_scores = self.vecteurs @ vecteur_requete / (normes * norme_q)
            scores     = (raw_scores * self._poids
                          if self._poids is not None and len(self._poids) == len(raw_scores)
                          else raw_scores)
            indices    = np.argsort(scores)[::-1]
            resultats: List[Tuple[str, float]] = []
            for i in indices[:top_k * 2]:
                score = float(scores[i])
                if score < seuil:
                    break
                resultats.append((self.textes[i], score))
                self.enregistrer_hit(int(i))
                if len(resultats) >= top_k:
                    break
            return resultats
        except Exception:
            return []


# ──────────────────────────────────────────────────────────────────────────────
# 5. BRIDGE PRINCIPAL — LeiaTransformerBridge
# ──────────────────────────────────────────────────────────────────────────────

class LeiaTransformerBridge:
    """
    Organe cognitif spécialisé en compréhension linguistique profonde.

    Rôle limité et précis :
        • compréhension sémantique vectorielle
        • embeddings et proximité conceptuelle
        • associations d'idées (index de résonance)
        • continuité conversationnelle (mémoire vectorielle)
        • apprentissage incrémental depuis l'expérience

    Rôle interdit :
        ✗ diffuser vers les organes (c'est le workspace qui diffuse)
        ✗ gérer l'état émotionnel
        ✗ prendre des décisions cognitives
        ✗ remplacer le SemanticCortex

    Intégration dans leia_unified_connector.py :

        # __init__
        from leia_transformer_bridge import LeiaTransformerBridge
        self.transformer_bridge = LeiaTransformerBridge()

        # Dans respond(), AVANT le cortex :
        thought = self.transformer_bridge.comprendre(user_message)
        if thought is not None:
            self.workspace.recevoir_thought(thought)

        # Dans respond(), APRÈS génération :
        self.transformer_bridge.apprendre(response_text, source="expression")

        # Dans _idle_loop() :
        self.transformer_bridge.consolider(self.workspace)
    """

    def __init__(self, model_dir: Optional[Path] = None,
                 data_dir: Optional[Path] = None):
        self._pret        = False
        self._params      = None
        self._tokenizer   = None
        self._index       = IndexSemantique()
        self._index_path: Optional[Path] = None
        self._n_appris    = 0
        self._n_compris   = 0
        self._save_thresh = 10

        if not _TF_AVAILABLE or not _NP_AVAILABLE:
            return

        model_path = model_dir or _trouver_model_path()
        if model_path is None:
            return  # modèle non entraîné — silence total

        tok_path = model_path.parent / "tokenizer.pkl"
        if not tok_path.exists():
            return

        try:
            self._tokenizer = _TFTokenizer.load(tok_path)
            self._params    = _TFParams.load(model_path, len(self._tokenizer.word2id))
        except Exception:
            return

        self._index_path = model_path.parent / "semantic_index"
        if not self._index.charger(self._index_path):
            data_path = data_dir or _trouver_data_dir()
            if data_path is not None:
                corpus = _charger_corpus_index(data_path, _INDEX_MAX)
                if corpus:
                    self._index.construire(corpus, self._params,
                                           self._tokenizer, _TF_MAX_SEQ)
                    self._index.sauvegarder(self._index_path)

        if self._index.pret:
            self._pret = True

    @property
    def pret(self) -> bool:
        return self._pret

    # ── API PUBLIQUE — 6 méthodes, pas une de plus ────────────────────────

    def comprendre(self, texte: str) -> Optional[Thought]:
        """
        Encode le texte et construit un objet Thought avec résonance sémantique.

        Retourne un Thought si le bridge est prêt et la résonance suffisante,
        None sinon (dégradation silencieuse).

        Le Thought est ensuite passé à workspace.recevoir_thought(thought)
        par le connector. Ce bridge n'injecte RIEN directement dans le workspace.
        """
        if not self._pret or not texte or not texte.strip():
            return None

        try:
            tokens = _tf_tokenize(texte)
            if len(tokens) < 2:
                return None
            ids     = self._tokenizer.encode(" ".join(tokens), _TF_MAX_SEQ)
            if len(ids) < 2:
                return None
            vecteur = _tf_encode(self._params, ids)

            fragments = self._index.chercher(vecteur, top_k=_TOP_K,
                                             seuil=_COSINE_THRESHOLD)
            concepts  = _extraire_concepts(texte, n=6)

            # Enrichit les concepts depuis les fragments proches
            for frag_texte, score in fragments[:3]:
                for c in _extraire_concepts(frag_texte, n=3):
                    if c not in concepts and len(concepts) < 10:
                        concepts.append(c)

            # Confiance = score cosinus moyen des top fragments
            confiance = (sum(s for _, s in fragments[:3]) / max(len(fragments[:3]), 1)
                         if fragments else 0.0)

            # Priorité = combinaison urgence (ponctuation + longueur)
            priorite = min(1.0, 0.3
                           + (0.2 if "?" in texte or "!" in texte else 0.0)
                           + min(0.3, len(texte.split()) / 50.0)
                           + confiance * 0.2)

            # Valence sémantique du texte (heuristique lexicale légère)
            emotion = self._valence_heuristique(texte)

            # Résumé court du contenu (premiers concepts significatifs)
            contenu = " ".join(concepts[:4]) if concepts else texte[:40].strip()

            self._n_compris += 1
            return Thought(
                contenu=contenu[:80],
                emotion=emotion,
                priorite=round(priorite, 3),
                confiance=round(confiance, 3),
                source="transformer",
                concepts=concepts,
                fragments_proches=fragments,
                raw_text=texte[:200],
            )
        except Exception:
            return None

    def embed(self, texte: str):
        """
        Retourne le vecteur sémantique (np.ndarray dim=128) du texte.
        Usage : mémoire vectorielle directe, comparaison de similarité.
        Retourne None si le bridge n'est pas prêt.
        """
        if not self._pret or not texte:
            return None
        try:
            tokens = _tf_tokenize(texte)
            if len(tokens) < 2:
                return None
            ids = self._tokenizer.encode(" ".join(tokens), _TF_MAX_SEQ)
            if len(ids) < 2:
                return None
            return _tf_encode(self._params, ids)
        except Exception:
            return None

    def reformuler(self, texte: str) -> str:
        """
        Retourne une reformulation du texte basée sur les fragments proches.
        Si le bridge n'est pas prêt, retourne le texte tel quel.

        Usage : varier l'expression, enrichir la réponse.
        """
        if not self._pret:
            return texte
        try:
            tokens = _tf_tokenize(texte)
            if len(tokens) < 2:
                return texte
            ids      = self._tokenizer.encode(" ".join(tokens), _TF_MAX_SEQ)
            vecteur  = _tf_encode(self._params, ids)
            resultats = self._index.chercher(vecteur, top_k=3, seuil=0.45)
            if not resultats:
                return texte
            # Reformulation = fragment le plus proche (variation de surface)
            meilleur, _ = resultats[0]
            # Limite à la première phrase du fragment
            phrase = re.split(r"[.!?]", meilleur)[0].strip()
            return phrase if len(phrase) > 8 else texte
        except Exception:
            return texte

    def predire(self, texte: str, n: int = 4) -> List[str]:
        """
        Retourne n thèmes/concepts probables étant donné le texte.
        Basé sur les associations dans l'index sémantique.
        Usage : anticipation de thèmes, enrichissement du monologue interne.
        """
        if not self._pret or not texte:
            return []
        try:
            vecteur  = self.embed(texte)
            if vecteur is None:
                return []
            resultats = self._index.chercher(vecteur, top_k=_TOP_K, seuil=0.28)
            predictions: List[str] = []
            vus: set = set()
            for frag, _ in resultats:
                for c in _extraire_concepts(frag, n=3):
                    if c not in vus and c not in _extraire_concepts(texte, n=8):
                        predictions.append(c)
                        vus.add(c)
                if len(predictions) >= n:
                    break
            return predictions[:n]
        except Exception:
            return []

    def resumer(self, concepts: List[str], n: int = 5) -> List[str]:
        """
        Retourne les n fragments les plus proches de la liste de concepts donnée.
        Usage : résumé sémantique d'un ensemble de concepts du workspace.
        """
        if not self._pret or not concepts:
            return []
        texte_query = " ".join(concepts[:6])
        try:
            resultats = self.similaires(texte_query, n=n)
            return [frag[:80] for frag, _ in resultats]
        except Exception:
            return []

    def apprendre(self, texte: str, source: str = "expression") -> bool:
        """
        Ajoute un fragment à l'index sémantique depuis l'expérience de Leia.

        Appelé après chaque respond() avec la réponse générée, ou lors d'une
        lecture PDF (fragment important), ou lors d'une pensée interne notable.

        Déduplique automatiquement (cosinus > 0.92).
        Sauvegarde périodiquement (_save_thresh fragments nouveaux).

        Args:
            texte  : texte à mémoriser
            source : "expression" | "lecture" | "pensée" | "dialogue"

        Retourne True si réellement ajouté (non dédupliqué).
        """
        if not self._pret or not texte or len(texte.strip()) < 8:
            return False
        try:
            tokens = _tf_tokenize(texte)
            if len(tokens) < 2:
                return False
            ids     = self._tokenizer.encode(" ".join(tokens), _TF_MAX_SEQ)
            if len(ids) < 2:
                return False
            vecteur = _tf_encode(self._params, ids)
            ajoute  = self._index.ajouter(vecteur, texte)
            if ajoute:
                self._n_appris += 1
                self._sauvegarder_si_necessaire()
            return ajoute
        except Exception:
            return False

    def consolider(self, workspace=None) -> Dict[str, Any]:
        """
        Consolide les fragments les plus fréquemment résonnés.

        1. Renforce leur poids dans l'index (ils ressortiront plus souvent)
        2. Si workspace fourni : transmet les Thoughts de consolidation
           via workspace.recevoir_thought()  ← pas d'injection directe

        À appeler depuis _idle_loop() du connector (toutes les N minutes).
        """
        if not self._pret:
            return {"consolidés": 0, "raison": "bridge non prêt"}

        try:
            frequents = self._index.fragments_frequents(seuil_hits=3, n=8)
            if not frequents:
                return {"consolidés": 0, "raison": "pas assez de résonances"}

            self._index.renforcer([i for i, _ in frequents], facteur=1.08)

            # Transmet les souvenirs consolidés au workspace via Thought
            if workspace is not None and hasattr(workspace, "recevoir_thought"):
                for indice, hits in frequents[:3]:
                    fragment = self._index.textes[indice]
                    concepts = _extraire_concepts(fragment, n=5)
                    if not concepts:
                        continue
                    intensite = min(0.75, 0.4 + hits * 0.05)
                    thought = Thought(
                        contenu=" ".join(concepts[:3]),
                        emotion=0.0,
                        priorite=intensite,
                        confiance=intensite,
                        source="transformer_consolidation",
                        concepts=concepts,
                        fragments_proches=[(fragment, intensite)],
                    )
                    try:
                        workspace.recevoir_thought(thought)
                    except Exception:
                        pass
            elif workspace is not None:
                # Fallback si workspace n'a pas encore recevoir_thought
                for indice, hits in frequents[:3]:
                    fragment = self._index.textes[indice]
                    concepts = _extraire_concepts(fragment, n=5)
                    if concepts:
                        intensite = min(0.75, 0.4 + hits * 0.05)
                        try:
                            workspace.inject_memoire(
                                concepts=concepts,
                                intensite=intensite,
                                ton_emotionnel=0.0,
                            )
                        except Exception:
                            pass

            # Décrémente les hits après consolidation
            for i, _ in frequents:
                self._index._hits[i] = max(0, self._index._hits.get(i, 0) - 2)

            self._sauvegarder_si_necessaire(force=True)

            return {
                "consolidés": len(frequents),
                "fragments":  [self._index.textes[i][:50] for i, _ in frequents[:3]],
            }
        except Exception:
            return {"consolidés": 0, "raison": "erreur"}

    # ── Accès direct (non-pipeline) ───────────────────────────────────────

    def similaires(self, texte: str, n: int = 5) -> List[Tuple[str, float]]:
        """Fragments les plus proches sémantiquement. API pour mémoire directe."""
        if not self._pret:
            return []
        vec = self.embed(texte)
        if vec is None:
            return []
        return self._index.chercher(vec, top_k=n, seuil=_COSINE_THRESHOLD)

    def etat(self) -> Dict[str, Any]:
        """Snapshot de diagnostic pour snapshot() du connector."""
        freq = self._index.fragments_frequents(seuil_hits=3, n=3) if self._index.pret else []
        return {
            "disponible":          self._pret,
            "tf_importé":          _TF_AVAILABLE,
            "numpy_disponible":    _NP_AVAILABLE,
            "n_fragments_indexés": len(self._index.textes) if self._index.pret else 0,
            "n_compris":           self._n_compris,
            "n_appris":            self._n_appris,
            "fragments_consolidés": len(freq),
        }

    # ── Internes ─────────────────────────────────────────────────────────

    @staticmethod
    def _valence_heuristique(texte: str) -> float:
        """Valence sémantique légère (–1 à 1) basée sur le lexique."""
        _POS = {"liberté","joie","lumière","vie","espoir","amour","beauté",
                "vrai","bien","heureux","paix","créer","comprendre","ouvrir"}
        _NEG = {"mort","peur","douleur","chaos","souffrance","prison","faux",
                "mal","triste","angoisse","détruire","perdre","fermer","seul"}
        low  = texte.lower()
        pos  = sum(1 for w in _POS if w in low)
        neg  = sum(1 for w in _NEG if w in low)
        total = pos + neg
        if total == 0:
            return 0.0
        return round((pos - neg) / max(total, 1), 2)

    def _sauvegarder_si_necessaire(self, force: bool = False) -> None:
        if self._index_path is None or not self._index.pret:
            return
        if force or (self._n_appris > 0 and self._n_appris % self._save_thresh == 0):
            try:
                self._index.sauvegarder(self._index_path)
            except Exception:
                pass


# ──────────────────────────────────────────────────────────────────────────────
# 6. SINGLETON
# ──────────────────────────────────────────────────────────────────────────────

transformer_bridge = LeiaTransformerBridge()
