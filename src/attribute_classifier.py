"""
PRADAS — Classification Sémantique en Cascade : Homme / Femme / Enfant (attribute_classifier.py).

Rôle : Deuxième étage optionnel (Safety-First) utilisant TinyCLIP (Zero-Shot
Vision-Langage) sur les vignettes des piétons déjà détectés et suivis, sans
jamais dégrader le rappel de YOLO :
    - HOMME   (taille nominale ~1,72 m)
    - FEMME   (taille nominale ~1,59 m)
    - ENFANT  (taille nominale ~1,30 m — déclenche la priorité enfant Euro NCAP)
    - INCONNU (cas trop petit, flou ou incertain, taille ~1,70 m)

Inclut : recadrage carré letterbox des 72 % supérieurs (anti-troncature tête),
débiaisage sur image grise neutre, porte de prudence et mise en cache temporelle.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from config.settings import AttributeConfig
from utils.logging_config import get_logger

logger = get_logger("attribute_classifier")


class PedestrianCategory(str, Enum):
    """Semantic pedestrian classification categories."""
    HOMME = "HOMME"
    FEMME = "FEMME"
    ENFANT = "ENFANT"
    INCONNU = "INCONNU"


# Ordre fixe des 3 classes sémantiques comparées dans TinyCLIP
_CATEGORY_ORDER: Tuple[PedestrianCategory, ...] = (
    PedestrianCategory.HOMME,
    PedestrianCategory.FEMME,
    PedestrianCategory.ENFANT,
)

# Descriptions textuelles (prompt ensemble) encodées une seule fois au démarrage
_DEFAULT_PROMPTS: Dict[PedestrianCategory, List[str]] = {
    PedestrianCategory.HOMME: [
        "a photo of a man",
        "a male adult",
        "a man walking",
        "a guy",
    ],
    PedestrianCategory.FEMME: [
        "a photo of a woman",
        "a female adult",
        "a woman walking",
        "a lady",
    ],
    PedestrianCategory.ENFANT: [
        "a photo of a child",
        "a young kid",
        "a little boy or little girl",
        "a small child walking",
    ],
}


@dataclass
class PedestrianAttribute:
    """Attribute classification result for a tracked pedestrian."""
    track_id: int
    category: PedestrianCategory = PedestrianCategory.INCONNU
    confidence: float = 0.0
    estimated_height_m: float = 1.70
    probabilities: Dict[str, float] = field(default_factory=dict)
    samples_count: int = 0

    # Convertit la fiche d'attributs du piéton en dictionnaire JSON (API/WebSocket).
    def to_dict(self) -> dict:
        """Convert to JSON-serializable dictionary."""
        return {
            "track_id": self.track_id,
            "category": self.category.value,
            "confidence": round(float(self.confidence), 3),
            "estimated_height_m": round(float(self.estimated_height_m), 2),
            "probabilities": {k: round(float(v), 3) for k, v in self.probabilities.items()},
            "samples_count": self.samples_count,
        }


# Extrait proprement le tenseur de caractéristiques quelle que soit la version de transformers.
def _extract_tensor(out: Any):
    """Safely extract feature tensor across transformers 4.x / 5.x return types."""
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if isinstance(out, (tuple, list)):
        return out[0]
    return out


class PedestrianAttributeClassifier:
    """
    Stage-2 lightweight classifier operating on tracked pedestrian crops.

    Features:
        - Prompt-ensembled class prototypes precomputed at initialization
        - Minimum bounding-box height gate to skip noisy distant crops
        - Batched CPU/GPU vision inference
        - Per-track temporal probability averaging & frame-interval caching
    """

    # Initialise la configuration, l'état du modèle TinyCLIP et le cache par piéton suivi.
    def __init__(self, config: Optional[AttributeConfig] = None):
        self.config = config or AttributeConfig()
        self._model: Any = None
        self._processor: Any = None
        self._device: str = "cpu"
        self._initialized: bool = False
        self._text_features = None
        self._prior_bias = None
        self._logit_scale: float = 100.0
        self._track_state: Dict[int, Dict[str, Any]] = {}

    # Indique si le modèle TinyCLIP a bien été chargé en mémoire.
    @property
    def is_initialized(self) -> bool:
        """Whether the Stage-2 model has been loaded."""
        return self._initialized

    # Charge TinyCLIP, précalcule les prototypes texte et mesure le biais sur image grise.
    def initialize(self, device: str = "cpu") -> bool:
        """Load the pretrained TinyCLIP model and precompute text prototypes."""
        if not self.config.enabled:
            logger.info("AttributeClassifier disabled in configuration.")
            return False

        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor

            self._device = device
            logger.info(f"Loading TinyCLIP attribute classifier: {self.config.model_name} on {device}")

            self._processor = CLIPProcessor.from_pretrained(self.config.model_name)
            self._model = CLIPModel.from_pretrained(self.config.model_name)
            self._model.to(device)
            self._model.eval()

            # Étape 1 : Précalcule un vecteur prototype (normalisé L2) pour chaque classe texte
            prototypes = []
            with torch.inference_mode():
                for cat in _CATEGORY_ORDER:
                    prompts = _DEFAULT_PROMPTS[cat]
                    inputs = self._processor(text=prompts, padding=True, return_tensors="pt")
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    raw = self._model.get_text_features(**inputs)
                    feats = _extract_tensor(raw).float()
                    feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                    proto = feats.mean(dim=0, keepdim=True)
                    proto = proto / proto.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                    prototypes.append(proto)

                self._text_features = torch.cat(prototypes, dim=0)  # [3, D]
                if hasattr(self._model, "logit_scale"):
                    self._logit_scale = float(self._model.logit_scale.exp().clamp(max=100.0).item())

                # Étape 2 : Mesure le biais a priori sur une image grise neutre (pour corriger tout favoritisme)
                gray_img = Image.fromarray(np.full((224, 224, 3), 128, dtype=np.uint8))
                gray_inputs = self._processor(images=[gray_img], return_tensors="pt")
                gray_inputs = {k: v.to(device) for k, v in gray_inputs.items()}
                raw_gray = self._model.get_image_features(**gray_inputs)
                gray_feats = _extract_tensor(raw_gray).float()
                gray_feats = gray_feats / gray_feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                raw_gray_logits = self._logit_scale * (gray_feats @ self._text_features.T)
                self._prior_bias = raw_gray_logits - raw_gray_logits.mean(dim=-1, keepdim=True)

            self._initialized = True
            logger.info("AttributeClassifier initialized successfully.")
            return True

        except Exception as e:
            logger.warning(f"Failed to initialize AttributeClassifier ({e}). Continuing without Stage-2 attributes.")
            self._initialized = False
            self._model = None
            self._processor = None
            self._text_features = None
            self._prior_bias = None
            return False

    # Renvoie la taille moyenne en mètres selon la catégorie (H=1,72 m, F=1,59 m, Enfant=1,30 m).
    def get_expected_height(self, category: PedestrianCategory) -> float:
        """Return nominal anthropometric height (meters) for pinhole distance estimation."""
        mapping = {
            PedestrianCategory.HOMME: self.config.height_homme_m,
            PedestrianCategory.FEMME: self.config.height_femme_m,
            PedestrianCategory.ENFANT: self.config.height_enfant_m,
            PedestrianCategory.INCONNU: self.config.height_default_m,
        }
        return float(mapping.get(category, self.config.height_default_m))

    # Découpe les 72 % supérieurs du piéton dans un carré gris (letterbox anti-troncature tête).
    def _extract_crop(self, frame: np.ndarray, bbox: List[float]) -> Optional[Image.Image]:
        """
        Extract a square letterboxed RGB PIL crop preserving head & upper body.

        For tall standing pedestrians (bh > 1.4 * bw), focuses on the upper 72%
        of the box and pads onto a neutral-gray square canvas so CLIPProcessor's
        center-crop never slices off the pedestrian's head.
        """
        if frame is None or frame.size == 0 or len(bbox) < 4:
            return None

        h_img, w_img = frame.shape[:2]
        x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        bw = x2 - x1
        bh = y2 - y1

        # Étape 1 : Adapte la taille minimale de découpe pour les vidéos < 720p (ex. 478p dashcam)
        scale = min(1.0, (h_img / 720.0) ** 1.2) if h_img > 0 else 1.0
        eff_min_h = max(45, int(round(self.config.min_crop_height * scale)))
        eff_min_w = max(20, int(round(self.config.min_crop_width * scale)))

        if bh < eff_min_h or bw < eff_min_w:
            return None

        # Étape 2 : Conserve les 72 % supérieurs (tête + épaules) pour les piétons debout
        y2_eff = y1 + bh * 0.72 if bh > bw * 1.4 else y2
        eff_h = y2_eff - y1

        # Étape 3 : Ajoute une légère marge de sécurité (5 %) et borne aux limites de l'image
        pad_x = bw * 0.05
        pad_y = eff_h * 0.05
        cx1 = int(max(0, round(x1 - pad_x)))
        cy1 = int(max(0, round(y1 - pad_y)))
        cx2 = int(min(w_img, round(x2 + pad_x)))
        cy2 = int(min(h_img, round(y2_eff + pad_y)))

        if cx2 <= cx1 + 10 or cy2 <= cy1 + 10:
            return None

        crop_bgr = frame[cy1:cy2, cx1:cx2]
        if crop_bgr.size == 0:
            return None

        # Étape 4 : Convertit BGR -> RGB et place dans un carré gris neutre (letterbox anti-troncature)
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        ch, cw = crop_rgb.shape[:2]
        if ch != cw:
            side = max(ch, cw)
            canvas = np.full((side, side, 3), 128, dtype=np.uint8)
            y_off = (side - ch) // 2
            x_off = (side - cw) // 2
            canvas[y_off:y_off + ch, x_off:x_off + cw] = crop_rgb
            crop_rgb = canvas

        return Image.fromarray(crop_rgb)

    # Lance la classification TinyCLIP par lots (similarité cosinus débiaisée + Softmax).
    def classify_crops(self, crops: List[Image.Image]) -> List[Dict[str, float]]:
        """Run batched vision-language classification on pedestrian crops."""
        if not crops or not self._initialized or self._model is None:
            return []

        import torch

        results: List[Dict[str, float]] = []
        bs = max(1, int(self.config.batch_size))

        with torch.inference_mode():
            for i in range(0, len(crops), bs):
                batch = crops[i:i + bs]
                inputs = self._processor(images=batch, return_tensors="pt")
                inputs = {k: v.to(self._device) for k, v in inputs.items()}
                # Étape 1 : Encode l'image en vecteur normalisé L2 dans l'espace 512D de TinyCLIP
                raw_img = self._model.get_image_features(**inputs)
                img_feats = _extract_tensor(raw_img).float()
                img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)

                # Étape 2 : Produit scalaire (similarité cosinus) * 100 - biais gris, puis Softmax -> [0 %, 100 %]
                logits = self._logit_scale * (img_feats @ self._text_features.T)
                if self._prior_bias is not None:
                    logits = logits - self._prior_bias
                probs = logits.softmax(dim=-1).cpu().numpy()

                for row in probs:
                    results.append({
                        cat.value: float(row[idx])
                        for idx, cat in enumerate(_CATEGORY_ORDER)
                    })

        return results

    # Détermine la catégorie finale (ou INCONNU via la porte de prudence) depuis les probabilités moyennes.
    def _build_attribute(
        self,
        track_id: int,
        avg_probs: np.ndarray,
        samples_count: int,
    ) -> PedestrianAttribute:
        """Resolve final category, confidence, and adaptive height from averaged probabilities."""
        sorted_probs = np.sort(avg_probs)
        best_idx = int(np.argmax(avg_probs))
        best_prob = float(avg_probs[best_idx])
        second_prob = float(sorted_probs[-2]) if len(sorted_probs) >= 2 else 0.0
        margin = best_prob - second_prob
        best_cat = _CATEGORY_ORDER[best_idx]

        # Porte de prudence : classe en INCONNU si la confiance ou la marge d'écart est insuffisante
        if best_prob < self.config.confidence_threshold or margin < self.config.min_margin:
            best_cat = PedestrianCategory.INCONNU

        prob_dict = {cat.value: float(avg_probs[idx]) for idx, cat in enumerate(_CATEGORY_ORDER)}
        return PedestrianAttribute(
            track_id=track_id,
            category=best_cat,
            confidence=best_prob,
            estimated_height_m=self.get_expected_height(best_cat),
            probabilities=prob_dict,
            samples_count=samples_count,
        )

    # Classifie les piétons actifs avec mise en cache et moyenne temporelle par track_id.
    def classify_tracked(
        self,
        frame: np.ndarray,
        tracked_pedestrians: List[Any],
        frame_index: int,
    ) -> Dict[int, PedestrianAttribute]:
        """
        Classify active tracked pedestrians in the current frame using cached/batched Stage-2 inference.

        Returns a dictionary mapping track_id -> PedestrianAttribute.
        """
        active_peds = [p for p in tracked_pedestrians if p.last_seen_frame == frame_index]
        all_ids = {p.track_id for p in tracked_pedestrians}

        # Prune expired track states
        stale_ids = [tid for tid in self._track_state if tid not in all_ids]
        for tid in stale_ids:
            del self._track_state[tid]

        output: Dict[int, PedestrianAttribute] = {}

        if not active_peds:
            return output

        if not self.config.enabled or not self._initialized:
            default_h = self.get_expected_height(PedestrianCategory.INCONNU)
            for ped in active_peds:
                output[ped.track_id] = PedestrianAttribute(
                    track_id=ped.track_id,
                    category=PedestrianCategory.INCONNU,
                    confidence=0.0,
                    estimated_height_m=default_h,
                    probabilities={},
                    samples_count=0,
                )
            return output

        to_classify: List[Tuple[Any, Image.Image]] = []

        for ped in active_peds:
            st = self._track_state.get(ped.track_id)
            should_run = False

            if st is None:
                should_run = True
            elif (
                st["count"] < self.config.max_samples_per_track
                and (frame_index - st["last_classified_frame"]) >= self.config.reclassify_interval
            ):
                should_run = True
            elif frame_index < st["last_classified_frame"]:
                # Session restarted cleanly without explicit reset
                del self._track_state[ped.track_id]
                st = None
                should_run = True

            if should_run:
                crop = self._extract_crop(frame, ped.bbox)
                if crop is not None:
                    to_classify.append((ped, crop))

        if to_classify:
            batch_probs = self.classify_crops([crop for _, crop in to_classify])
            for (ped, _), prob_dict in zip(to_classify, batch_probs):
                prob_vec = np.array([prob_dict[cat.value] for cat in _CATEGORY_ORDER], dtype=np.float64)
                st = self._track_state.get(ped.track_id)
                if st is None:
                    st = {
                        "prob_sum": prob_vec,
                        "count": 1,
                        "last_classified_frame": frame_index,
                        "result": None,
                    }
                    self._track_state[ped.track_id] = st
                else:
                    st["prob_sum"] = st["prob_sum"] + prob_vec
                    st["count"] += 1
                    st["last_classified_frame"] = frame_index

                avg_probs = st["prob_sum"] / float(st["count"])
                st["result"] = self._build_attribute(ped.track_id, avg_probs, st["count"])

        default_h = self.get_expected_height(PedestrianCategory.INCONNU)
        for ped in active_peds:
            st = self._track_state.get(ped.track_id)
            if st is not None and st.get("result") is not None:
                output[ped.track_id] = st["result"]
            else:
                output[ped.track_id] = PedestrianAttribute(
                    track_id=ped.track_id,
                    category=PedestrianCategory.INCONNU,
                    confidence=0.0,
                    estimated_height_m=default_h,
                    probabilities={},
                    samples_count=0,
                )

        return output

    # Vide l'historique de classification entre deux sessions ou changements de vidéo.
    def reset(self) -> None:
        """Clear cached per-track classification state."""
        self._track_state.clear()
        logger.info("AttributeClassifier state cleared.")
