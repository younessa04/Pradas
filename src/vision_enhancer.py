"""
PRADAS — Amélioration Basse Luminosité / Vision Nocturne (vision_enhancer.py).

Rôle : Détecte automatiquement les images sombres ou nocturnes à partir de leur
luminosité moyenne et améliore leur visibilité via une correction Gamma (éclaircit
les zones sombres sans saturer les phares) suivie d'un filtre CLAHE (renforcement
du contraste local par blocs 8x8 sur le canal de luminance LAB).
En plein jour (luminosité >= seuil), le module ne modifie rien (0 ms de surcoût).
"""

import cv2
import numpy as np
from typing import Optional

from config.settings import NightEnhancementConfig
from utils.logging_config import get_logger

logger = get_logger("vision_enhancer")


class VisionEnhancer:
    """
    Enhances low-light / nighttime video frames for improved detection.

    Supports:
        - Gamma correction (brightens dark regions).
        - CLAHE (Contrast Limited Adaptive Histogram Equalization).
        - Combined mode applying both techniques.
        - Automatic detection of low-light conditions.
    """

    # Initialise le filtre CLAHE et précalcule la table LUT de correction Gamma.
    def __init__(self, config: Optional[NightEnhancementConfig] = None):
        """
        Args:
            config: Enhancement configuration. Uses defaults if None.
        """
        self.config = config or NightEnhancementConfig()
        # Étape 1 : Initialise le filtre CLAHE (contraste local adaptatif par blocs)
        self._clahe = cv2.createCLAHE(
            clipLimit=self.config.clahe_clip_limit,
            tileGridSize=self.config.clahe_grid_size
        )
        # Étape 2 : Précalcule la table de correspondance (LUT) pour accélérer la correction Gamma
        self._gamma_lut = self._build_gamma_lut(self.config.gamma)
        logger.info(f"VisionEnhancer initialized: mode={self.config.mode}, "
                    f"gamma={self.config.gamma}, "
                    f"clahe_clip={self.config.clahe_clip_limit}")

    # Construit la table de correspondance (0..255) pour accélérer la correction Gamma.
    def _build_gamma_lut(self, gamma: float) -> np.ndarray:
        """Build lookup table for gamma correction (gamma < 1.0 brightens dark regions)."""
        # Formule : out = ((in / 255) ^ gamma) * 255 (gamma < 1 éclaircit les zones sombres)
        gamma_val = max(gamma, 0.01)
        table = np.array([
            ((i / 255.0) ** gamma_val) * 255
            for i in range(256)
        ], dtype=np.uint8)
        return table

    # Détermine si l'image est sombre en comparant sa luminance moyenne au seuil.
    def _is_low_light(self, frame: np.ndarray) -> bool:
        """
        Detect if the frame is low-light based on average luminance.

        Args:
            frame: BGR frame.

        Returns:
            True if average luminance is below threshold.
        """
        if frame is None or frame.size == 0:
            return False
        # Convertit en niveaux de gris et compare la luminosité moyenne au seuil (ex. 80/255)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        avg_luminance = float(np.mean(gray))
        return avg_luminance < self.config.luminance_threshold

    # Applique la correction Gamma via la table LUT pour éclaircir les zones sombres.
    def _apply_gamma(self, frame: np.ndarray) -> np.ndarray:
        """Apply gamma correction using precomputed LUT."""
        # Applique instantanément la correction Gamma via la table précalculée
        return cv2.LUT(frame, self._gamma_lut)

    # Renforce le contraste local sur le canal L (LAB) sans altérer les couleurs.
    def _apply_clahe(self, frame: np.ndarray) -> np.ndarray:
        """
        Apply CLAHE on the L channel of LAB color space.

        This preserves color while enhancing contrast.
        """
        # Étape 1 : Convertit BGR -> LAB pour séparer la luminosité (L) des couleurs (A, B)
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        # Étape 2 : Renforce le contraste local uniquement sur la luminance L (préserve les couleurs)
        l_enhanced = self._clahe.apply(l_channel)
        # Étape 3 : Recompose l'image et reconvertit en BGR pour YOLO
        lab_enhanced = cv2.merge([l_enhanced, a_channel, b_channel])
        return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

    # Améliore automatiquement l'image la nuit (Gamma + CLAHE) et ne fait rien de jour.
    def enhance(self, frame: np.ndarray) -> np.ndarray:
        """
        Enhance a video frame if low-light conditions are detected.

        Args:
            frame: Input BGR frame (OpenCV format).

        Returns:
            Enhanced frame (same dimensions and dtype as input),
            or the original frame if enhancement is not needed/disabled.
        """
        # Étape 1 : Vérifie que l'image reçue est valide
        if frame is None or frame.size == 0:
            logger.warning("Empty or None frame passed to enhance().")
            return frame if frame is not None else np.empty((0, 0, 3), dtype=np.uint8)

        mode = self.config.mode.lower()

        # Étape 2 : Si le mode nuit est désactivé ('never'), renvoie l'image brute
        if mode == "never":
            return frame

        # Étape 3 : En mode 'auto', ne traite l'image que si elle est sombre (0 ms de jour)
        if mode == "auto":
            if not self._is_low_light(frame):
                return frame

        # Étape 4 : Chaîne le rehaussement nocturne (Gamma puis CLAHE)
        try:
            enhanced = self._apply_gamma(frame)
            enhanced = self._apply_clahe(enhanced)
            return enhanced
        except cv2.error as e:
            logger.error(f"OpenCV error during enhancement: {e}")
            return frame

    # Calcule et renvoie la luminosité moyenne [0, 255] d'une image.
    def get_luminance(self, frame: np.ndarray) -> float:
        """
        Get average luminance of a frame.

        Args:
            frame: BGR frame.

        Returns:
            Average luminance value (0-255). Returns 0 for invalid frames.
        """
        if frame is None or frame.size == 0:
            return 0.0
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return float(np.mean(gray))
