"""
PRADAS — Estimation de Profondeur et Distance sans LiDAR (depth_estimator.py).

Rôle : Estime la profondeur relative d'une scène monoculaire via le réseau
MiDaS (valeur dans [0, 1], plus grande = plus proche), extrait la médiane sur
la boîte rétrécie de 20 % pour chaque piéton, puis calcule une distance en mètres
par fusion hybride entre :
    - le modèle optique sténopé adaptatif Z = (f_y * H_réel) / h_px ;
    - la profondeur relative MiDaS (poids 0 % en gros plan <= 1,8 m, jusqu'à 40 % >= 5 m).

Limite importante : MiDaS fournit une profondeur RELATIVE (sans unité métrique)
tant qu'aucune calibration caméra physique n'est renseignée.
"""

import cv2
import numpy as np
from typing import List, Optional, Tuple

from config.settings import DepthConfig
from utils.logging_config import get_logger

logger = get_logger("depth_estimator")


class MiDaSDepthEstimator:
    """
    Monocular relative depth estimator using MiDaS.

    Produces relative depth maps where higher values indicate closer objects
    (after inversion). Does NOT produce calibrated metric distance.

    Attributes:
        _model: MiDaS model instance.
        _transform: MiDaS input preprocessing transform.
        _initialized: Whether the model has been loaded.
        _calibration: Optional calibration parameters for metric conversion.
    """

    # Initialise la configuration MiDaS et les paramètres de calibration optionnels.
    def __init__(self, config: Optional[DepthConfig] = None):
        """
        Args:
            config: Depth estimation configuration.
        """
        self.config = config or DepthConfig()
        self._model = None
        self._transform = None
        self._device = "cpu"
        self._initialized = False
        self._calibration: Optional[dict] = None  # For future metric extension

    # Charge le modèle de profondeur MiDaS et sa transformation d'entrée (une seule fois).
    def initialize(self, device: str = "cpu") -> bool:
        """
        Load the MiDaS model and preprocessing transform.

        Args:
            device: "cpu" or "cuda".

        Returns:
            True if model loaded successfully.
        """
        try:
            import torch

            self._device = device
            model_type = self.config.midas_model_type

            logger.info(f"Loading MiDaS model: {model_type} on {device}")

            # Étape 1 : Charge le modèle MiDaS (ex. MiDaS_small) via torch.hub
            self._model = torch.hub.load(
                "intel-isl/MiDaS", model_type,
                trust_repo=True
            )
            self._model.to(device)
            self._model.eval()

            # Étape 2 : Charge la transformation de prétraitement adaptée au modèle choisi
            midas_transforms = torch.hub.load(
                "intel-isl/MiDaS", "transforms",
                trust_repo=True
            )

            if model_type in ("DPT_Large", "DPT_Hybrid"):
                self._transform = midas_transforms.dpt_transform
            else:
                self._transform = midas_transforms.small_transform

            self._initialized = True
            logger.info("MiDaS model loaded successfully.")
            return True

        except Exception as e:
            logger.error(f"Failed to load MiDaS model: {e}")
            self._initialized = False
            return False

    # Indique si le modèle MiDaS est prêt à estimer la profondeur.
    @property
    def is_initialized(self) -> bool:
        """Check if the model is ready for inference."""
        return self._initialized and self._model is not None

    # Génère la carte de profondeur relative normalisée [0, 1] (plus élevé = plus proche).
    def estimate_depth(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Estimate relative depth map for the given frame.

        Args:
            frame: BGR frame (OpenCV format).

        Returns:
            Depth map aligned to frame dimensions (float32),
            where HIGHER values = CLOSER to camera.
            None if estimation fails.
        """
        if not self.is_initialized:
            logger.warning("Depth estimator not initialized.")
            return None

        if frame is None or frame.size == 0:
            return None

        try:
            import torch

            h, w = frame.shape[:2]

            # Étape 1 : Convertit l'image BGR (OpenCV) en RGB (attendu par MiDaS)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Étape 2 : Applique le redimensionnement et la normalisation propres à MiDaS
            input_batch = self._transform(frame_rgb).to(self._device)

            # Étape 3 : Inférence sans calcul de gradient (mode évaluation rapide)
            with torch.no_grad():
                prediction = self._model(input_batch)

                # Redimensionne la carte de profondeur à la taille exacte de la vidéo originale
                prediction = torch.nn.functional.interpolate(
                    prediction.unsqueeze(1),
                    size=(h, w),
                    mode="bicubic",
                    align_corners=False,
                ).squeeze()

            depth_map = prediction.cpu().numpy()

            # Étape 4 : Normalise la profondeur relative dans l'intervalle [0, 1] (plus haut = plus proche)
            depth_min = depth_map.min()
            depth_max = depth_map.max()
            if depth_max - depth_min > 1e-6:
                depth_map = (depth_map - depth_min) / (depth_max - depth_min)
            else:
                depth_map = np.zeros_like(depth_map)

            return depth_map.astype(np.float32)

        except Exception as e:
            logger.error(f"Depth estimation error: {e}")
            return None

    # Extrait la profondeur médiane d'un piéton sur sa boîte rétrécie de 20 %.
    def get_pedestrian_depth(
        self,
        depth_map: np.ndarray,
        bbox: List[float],
        shrink_factor: Optional[float] = None
    ) -> Optional[float]:
        """
        Estimate the relative depth for a pedestrian given their bounding box.

        Uses the median of valid depth pixels within a shrunk ROI to
        avoid including background pixels.

        Args:
            depth_map: Depth map from estimate_depth().
            bbox: Bounding box [x1, y1, x2, y2].
            shrink_factor: Fraction to shrink the ROI inward (0-0.5).
                Defaults to config value.

        Returns:
            Relative depth value (0-1 range), where higher = closer.
            None if the ROI is invalid or empty.

        Note:
            This is a RELATIVE depth indicator. It does NOT represent
            calibrated metric distance (meters).
        """
        if depth_map is None or depth_map.size == 0:
            return None

        if len(bbox) < 4:
            return None

        h, w = depth_map.shape[:2]
        sf = shrink_factor if shrink_factor is not None else self.config.roi_shrink_factor

        x1, y1, x2, y2 = bbox[:4]

        # Rétrécit la région (ROI) de 20 % vers le centre pour éviter de mesurer le décor arrière
        bw = x2 - x1
        bh = y2 - y1
        x1_s = int(max(0, x1 + bw * sf))
        y1_s = int(max(0, y1 + bh * sf))
        x2_s = int(min(w, x2 - bw * sf))
        y2_s = int(min(h, y2 - bh * sf))

        if x2_s <= x1_s or y2_s <= y1_s:
            return None

        roi = depth_map[y1_s:y2_s, x1_s:x2_s]
        if roi.size == 0:
            return None

        # Prend la médiane (robuste aux pixels aberrants)
        median_depth = float(np.median(roi))
        return median_depth

    # Convertit la carte de profondeur en image couleur (colormap MAGMA) pour inspection.
    def depth_to_visualization(self, depth_map: np.ndarray) -> np.ndarray:
        """
        Convert depth map to a colored visualization.

        Args:
            depth_map: Normalized depth map (0-1 float32).

        Returns:
            BGR colorized depth map (uint8).
        """
        if depth_map is None or depth_map.size == 0:
            return np.zeros((100, 100, 3), dtype=np.uint8)

        # Scale to 0-255
        depth_vis = (depth_map * 255).astype(np.uint8)
        # Apply colormap
        colored = cv2.applyColorMap(depth_vis, cv2.COLORMAP_MAGMA)
        return colored

    # Enregistre les paramètres affines (scale, offset) d'une calibration caméra physique.
    def set_calibration(
        self,
        scale: float,
        offset: float,
        unit: str = "meters"
    ) -> None:
        """
        Set calibration parameters for metric depth conversion.

        When calibration is set, get_metric_distance() can return
        approximate metric distances.

        Args:
            scale: Multiplicative scale factor.
            offset: Additive offset.
            unit: Distance unit (default: "meters").
        """
        self._calibration = {
            "scale": scale,
            "offset": offset,
            "unit": unit
        }
        logger.info(f"Depth calibration set: scale={scale}, offset={offset}, unit={unit}")

    # Calcule la distance en mètres par fusion hybride Sténopé adaptatif + MiDaS (et correctif gros plan).
    def get_metric_distance(
        self,
        relative_depth: Optional[float],
        bbox: Optional[List[float]] = None,
        frame_height: int = 720,
        expected_height_m: Optional[float] = None
    ) -> Optional[float]:
        """
        Convert relative depth and optical geometry to estimated metric distance (meters).
        Uses camera calibration if configured; otherwise computes calibrated optical distance.

        Args:
            relative_depth: Relative depth value from get_pedestrian_depth().
            bbox: Optional bounding box [x1, y1, x2, y2].
            frame_height: Image frame height in pixels.
            expected_height_m: Adaptive anthropometric height in meters (e.g. 1.72 for man, 1.59 for woman, 1.30 for child).

        Returns:
            Estimated distance in meters, or None if inputs are invalid.
        """
        # Étape 1 : Si une calibration affine est configurée, l'utilise directement
        if self._calibration is not None and relative_depth is not None:
            try:
                distance = self._calibration["scale"] * relative_depth + self._calibration["offset"]
                return max(0.0, distance)
            except (KeyError, TypeError):
                pass

        # Sans calibration ni boîte englobante, impossible de calculer une distance en mètres
        if bbox is None:
            return None

        # Étape 2 : Modèle optique sténopé (Thalès) : d_geom = (H_eff * f_y) / h_bbox
        if len(bbox) >= 4:
            bw = max(1.0, float(bbox[2] - bbox[0]))
            bh = max(1.0, float(bbox[3] - bbox[1]))
            fh = max(360, frame_height)
            fy = 0.9 * fh  # Focale verticale approximative en pixels
            # Utilise la hauteur anthropométrique adaptée (Homme/Femme/Enfant) ou 1,70 m par défaut
            h_real = float(expected_height_m) if (expected_height_m is not None and expected_height_m > 0.3) else 1.70

            aspect = bw / bh
            height_ratio = bh / fh
            touches_bottom = float(bbox[3]) >= 0.94 * fh

            # Étape 3 : Correctif troncature gros plan (ex. buste seul devant webcam coupé en bas)
            if touches_bottom and aspect > 0.60:
                visible_fraction = max(0.28, min(1.0, 0.45 / aspect))
                h_eff = h_real * visible_fraction
            else:
                h_eff = h_real

            d_geom = (h_eff * fy) / bh

            # Étape 4 : Fusion hybride adaptative Sténopé + MiDaS
            if relative_depth is not None and 0.0 <= relative_depth <= 1.0:
                # Conversion linéaire de la profondeur relative MiDaS vers une plage urbaine [0.8m, 22.8m]
                d_rel = 0.8 + (1.0 - relative_depth) * 22.0
                # Poids MiDaS = 0 % en gros plan (<= 1.8m), montée progressive jusqu'à 40 % à partir de 5m
                if height_ratio >= 0.55 or d_geom <= 1.8:
                    w_midas = 0.0
                elif d_geom < 5.0:
                    w_midas = 0.40 * ((d_geom - 1.8) / 3.2)
                else:
                    w_midas = 0.40
                dist = (1.0 - w_midas) * d_geom + w_midas * d_rel
            else:
                dist = d_geom
            # Borne la distance finale entre 0,4 m et 60 m
            return max(0.4, min(60.0, round(float(dist), 1)))

        return None
