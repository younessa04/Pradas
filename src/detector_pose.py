"""
PRADAS — Détection de Piétons et Estimation de Pose (detector_pose.py).

Rôle : Charge le modèle de détection YOLO entraîné (par défaut YOLO26s `best_v3.pt`)
une seule fois en mémoire, puis détecte tous les piétons présents dans une image.
Renvoie une liste d'objets structurés `PedestrianDetection` contenant les boîtes
englobantes [x1, y1, x2, y2], les scores de confiance et, si disponibles, les
17 points clés articulaires (squelette COCO).
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from config.settings import DetectionConfig
from utils.logging_config import get_logger

logger = get_logger("detector_pose")


# Indices des 17 points clés articulaires (standard COCO : tête, épaules, bras, hanches, jambes)
KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle"
]

# Paires d'indices à relier pour dessiner le squelette du piéton
SKELETON_CONNECTIONS = [
    (0, 1), (0, 2), (1, 3), (2, 4),        # Head
    (5, 6),                                  # Shoulders
    (5, 7), (7, 9), (6, 8), (8, 10),        # Arms
    (5, 11), (6, 12),                        # Torso
    (11, 12),                                # Hips
    (11, 13), (13, 15), (12, 14), (14, 16),  # Legs
]


@dataclass
class PedestrianDetection:
    """
    Structured detection result for a single pedestrian.

    Attributes:
        bbox: Bounding box [x1, y1, x2, y2] in pixel coordinates.
        confidence: Detection confidence score [0, 1].
        class_id: Object class ID (0 = person in COCO).
        keypoints: Nx3 array of (x, y, confidence) for each keypoint.
            None if keypoints are not available.
        frame_index: Source frame index.
    """
    bbox: List[float]
    confidence: float
    class_id: int = 0
    keypoints: Optional[np.ndarray] = None
    frame_index: int = 0

    # Renvoie les coordonnées (x, y) du centre de la boîte englobante.
    @property
    def center(self) -> Tuple[float, float]:
        """Bounding box center (x, y)."""
        return (
            (self.bbox[0] + self.bbox[2]) / 2.0,
            (self.bbox[1] + self.bbox[3]) / 2.0
        )

    # Renvoie la hauteur en pixels de la boîte englobante.
    @property
    def height(self) -> float:
        """Bounding box height."""
        return max(0.0, self.bbox[3] - self.bbox[1])

    # Renvoie la largeur en pixels de la boîte englobante.
    @property
    def width(self) -> float:
        """Bounding box width."""
        return max(0.0, self.bbox[2] - self.bbox[0])

    # Renvoie la surface en pixels² de la boîte englobante.
    @property
    def area(self) -> float:
        """Bounding box area."""
        return self.width * self.height

    # Récupère un point clé articulaire précis (x, y, confiance) par son nom COCO.
    def get_keypoint(self, name: str) -> Optional[Tuple[float, float, float]]:
        """
        Get a specific keypoint by name.

        Args:
            name: Keypoint name (e.g., "nose", "left_shoulder").

        Returns:
            (x, y, confidence) or None if not available.
        """
        if self.keypoints is None:
            return None
        if name not in KEYPOINT_NAMES:
            return None
        idx = KEYPOINT_NAMES.index(name)
        if idx < len(self.keypoints):
            kp = self.keypoints[idx]
            return (float(kp[0]), float(kp[1]), float(kp[2]))
        return None

    # Calcule le point milieu entre les deux épaules si elles sont bien visibles.
    def get_shoulder_center(self) -> Optional[Tuple[float, float]]:
        """Get center point between shoulders if both visible."""
        ls = self.get_keypoint("left_shoulder")
        rs = self.get_keypoint("right_shoulder")
        if ls and rs and ls[2] > 0.3 and rs[2] > 0.3:
            return ((ls[0] + rs[0]) / 2.0, (ls[1] + rs[1]) / 2.0)
        return None

    # Calcule le point milieu entre les deux hanches si elles sont bien visibles.
    def get_hip_center(self) -> Optional[Tuple[float, float]]:
        """Get center point between hips if both visible."""
        lh = self.get_keypoint("left_hip")
        rh = self.get_keypoint("right_hip")
        if lh and rh and lh[2] > 0.3 and rh[2] > 0.3:
            return ((lh[0] + rh[0]) / 2.0, (lh[1] + rh[1]) / 2.0)
        return None

    # Estime l'orientation du torse (face/profil) à partir de l'écart entre les épaules.
    def estimate_torso_orientation(self) -> Optional[str]:
        """
        Estimate torso orientation from shoulder keypoints.

        This is an IMAGE-PLANE estimate only. It does not reliably indicate
        real-world body facing direction without camera calibration.

        Returns:
            "facing_left", "facing_right", "facing_camera", or None.
        """
        # Sécurité : vérifie la visibilité des deux épaules (confiance >= 0.3)
        ls = self.get_keypoint("left_shoulder")
        rs = self.get_keypoint("right_shoulder")
        if not ls or not rs or ls[2] < 0.3 or rs[2] < 0.3:
            return None

        # Compare l'écart entre les épaules à la largeur totale de la boîte
        shoulder_width = abs(rs[0] - ls[0])
        shoulder_height_diff = abs(rs[1] - ls[1])

        # Épaules très resserrées => piéton probablement de profil
        bbox_w = self.width
        if bbox_w > 0 and shoulder_width / bbox_w < 0.15:
            if ls[0] < rs[0]:
                return "facing_right"
            return "facing_left"

        # Épaules larges et symétriques => piéton probablement face à la caméra
        if bbox_w > 0 and shoulder_width / bbox_w > 0.3:
            return "facing_camera"

        return None


class PedestrianDetectorPose:
    """
    Detects pedestrians and extracts pose keypoints using YOLOv8.

    The model is loaded once at initialization to avoid per-frame overhead.
    """

    # Initialise le détecteur avec la configuration YOLO (modèle, seuils, résolution).
    def __init__(self, config: Optional[DetectionConfig] = None):
        """
        Args:
            config: Detection configuration. Uses defaults if None.
        """
        self.config = config or DetectionConfig()
        self._model = None
        self._device = "cpu"
        self._initialized = False

    # Charge le fichier de poids YOLO (ex. best_v3.pt) une seule fois sur CPU ou GPU.
    def initialize(self, device: str = "cpu") -> bool:
        """
        Load the YOLOv8 pose model.

        Args:
            device: "cpu" or "cuda".

        Returns:
            True if model loaded successfully.
        """
        try:
            # Charge le fichier de poids YOLO (ex. best_v3.pt) une seule fois en mémoire
            from ultralytics import YOLO

            self._device = device
            logger.info(f"Loading YOLO pose model: {self.config.yolo_pose_model} on {device}")
            self._model = YOLO(self.config.yolo_pose_model)
            self._initialized = True
            logger.info("YOLO pose model loaded successfully.")
            return True
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            self._initialized = False
            return False

    # Indique si le modèle YOLO est chargé et prêt pour l'inférence.
    @property
    def is_initialized(self) -> bool:
        """Check if model is ready for inference."""
        return self._initialized and self._model is not None

    # Détecte les piétons sur une image et renvoie la liste d'objets PedestrianDetection.
    def detect(
        self,
        frame: np.ndarray,
        frame_index: int = 0
    ) -> List[PedestrianDetection]:
        """
        Detect pedestrians and extract pose keypoints from a frame.

        Args:
            frame: BGR frame (OpenCV format).
            frame_index: Current frame index for tracking context.

        Returns:
            List of PedestrianDetection objects. Empty list if no detections
            or model not initialized.
        """
        # Étape 1 : Vérifie que le modèle est chargé et que l'image est valide
        if not self.is_initialized:
            logger.warning("Detector not initialized. Call initialize() first.")
            return []

        if frame is None or frame.size == 0:
            return []

        detections: List[PedestrianDetection] = []

        # Étape 2 : Lance l'inférence YOLO filtrée uniquement sur la classe piéton (class_id = 0)
        try:
            results = self._model(
                frame,
                conf=self.config.confidence_threshold,
                iou=self.config.iou_threshold,
                device=self._device,
                max_det=self.config.max_detections,
                imgsz=self.config.imgsz,
                verbose=False,
                classes=[self.config.person_class_id]
            )

            if not results or len(results) == 0:
                return []

            result = results[0]

            # Étape 3 : Récupère les boîtes englobantes et vérifie la présence éventuelle des keypoints
            if result.boxes is None or len(result.boxes) == 0:
                return []

            boxes = result.boxes
            n_detections = len(boxes)

            # Détecte si le modèle fournit aussi les 17 points clés de pose (modèle *-pose.pt)
            has_keypoints = (
                hasattr(result, 'keypoints') and
                result.keypoints is not None and
                result.keypoints.data is not None and
                len(result.keypoints.data) > 0
            )

            # Étape 4 : Convertit chaque détection brute en objet structuré PedestrianDetection
            for i in range(n_detections):
                # Coordonnées [x1, y1, x2, y2] en pixels
                xyxy = boxes.xyxy[i].cpu().numpy()
                bbox = [float(xyxy[0]), float(xyxy[1]),
                        float(xyxy[2]), float(xyxy[3])]

                # Score de confiance [0, 1] et identifiant de classe
                conf = float(boxes.conf[i].cpu().numpy())

                cls_id = int(boxes.cls[i].cpu().numpy())

                # Filtre de sécurité : ne conserve que les piétons
                if cls_id != self.config.person_class_id:
                    continue

                # Ignore les boîtes dégénérées (largeur ou hauteur nulle/négative)
                if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                    continue

                # Extraction des points clés si disponibles (normalisés en 3 colonnes : x, y, conf)
                kps = None
                if has_keypoints and i < len(result.keypoints.data):
                    kp_data = result.keypoints.data[i].cpu().numpy()
                    # Forme attendue : (17, 3) pour COCO
                    if kp_data.ndim == 2 and kp_data.shape[-1] >= 2:
                        if kp_data.shape[-1] == 2:
                            conf_col = np.ones((kp_data.shape[0], 1))
                            kp_data = np.hstack([kp_data, conf_col])
                        kps = kp_data

                # Ajoute la détection validée à la liste de sortie
                detections.append(PedestrianDetection(
                    bbox=bbox,
                    confidence=conf,
                    class_id=cls_id,
                    keypoints=kps,
                    frame_index=frame_index
                ))

        except Exception as e:
            logger.error(f"Detection error at frame {frame_index}: {e}")

        return detections

    # Exécute YOLO et renvoie l'objet brut Results d'Ultralytics sans conversion.
    def detect_raw(self, frame: np.ndarray) -> object:
        """
        Run raw YOLO inference and return the Ultralytics Results object.

        Useful for the tracker which needs the raw results for ByteTrack.

        Args:
            frame: BGR frame.

        Returns:
            Ultralytics Results object, or None on error.
        """
        if not self.is_initialized or frame is None or frame.size == 0:
            return None
        try:
            results = self._model(
                frame,
                conf=self.config.confidence_threshold,
                iou=self.config.iou_threshold,
                device=self._device,
                max_det=self.config.max_detections,
                imgsz=self.config.imgsz,
                verbose=False,
                classes=[self.config.person_class_id]
            )
            return results
        except Exception as e:
            logger.error(f"Raw detection error: {e}")
            return None
