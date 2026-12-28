"""
PRADAS — Visualisation et Annotations Vidéo (visualization.py).

Rôle : Dessine sur une copie de chaque image (sans modifier l'originale) toutes
les informations visuelles destinées à l'utilisateur et au Cockpit :
    - couloir semi-transparent "ZONE DE DANGER" ;
    - boîtes englobantes colorées selon le risque (Vert / Orange / Rouge) ;
    - étiquettes (ID ByteTrack, catégorie H/F/Enfant, confiance, distance, TTC) ;
    - squelette de pose (si présent), barre verticale de profondeur MiDaS ;
    - flèche de direction de mouvement, bandeau d'alerte HIGH RISK et HUD (FPS, latence).
"""

import cv2
import numpy as np
from typing import Dict, List, Optional, Tuple

from src.tracker import TrackedPedestrian
from src.detector_pose import SKELETON_CONNECTIONS, PedestrianDetection
from src.intent_analyzer import IntentResult, IntentState
from src.risk_ttc_engine import RiskAssessment, RiskLevel, DangerZoneStatus
from utils.logging_config import get_logger

logger = get_logger("visualization")

# Palette de couleurs OpenCV au format BGR selon le niveau de risque
COLORS = {
    RiskLevel.LOW: (0, 200, 0),       # Vert : faible risque
    RiskLevel.MEDIUM: (0, 180, 255),   # Orange : vigilance / approche
    RiskLevel.HIGH: (0, 0, 255),       # Rouge : danger critique
}

SKELETON_COLOR = (255, 200, 100)  # Cyan clair pour les os du squelette
DANGER_ZONE_COLOR = (0, 100, 255)  # Orange-rouge pour le couloir de danger
DANGER_ZONE_FILL_ALPHA = 0.15      # Transparence du remplissage (15 %)
INFO_COLOR = (255, 255, 255)       # Blanc pour le texte du HUD
INFO_BG_COLOR = (40, 40, 40)       # Gris foncé pour le fond des étiquettes


class FrameVisualizer:
    """
    Renders annotated frames with detection, tracking, and risk information.

    Does NOT mutate model output tensors or the original frame.
    """

    # Configure les options d'affichage (squelette, debug, barre MiDaS, zone de danger).
    def __init__(
        self,
        show_skeleton: bool = True,
        show_debug: bool = False,
        show_depth_indicator: bool = True,
        show_danger_zone: bool = True,
        font_scale: float = 0.5,
        thickness: int = 2
    ):
        """
        Args:
            show_skeleton: Whether to draw pose skeletons.
            show_debug: Whether to show detailed debug info.
            show_depth_indicator: Whether to show depth bar.
            show_danger_zone: Whether to draw the danger zone.
            font_scale: Font scale for text labels.
            thickness: Line thickness for bounding boxes.
        """
        self.show_skeleton = show_skeleton
        self.show_debug = show_debug
        self.show_depth_indicator = show_depth_indicator
        self.show_danger_zone = show_danger_zone
        self.font_scale = font_scale
        self.thickness = thickness
        self._font = cv2.FONT_HERSHEY_SIMPLEX

    # Superpose toutes les annotations (zone, boîtes, alertes, HUD) sur une copie de l'image.
    def draw(
        self,
        frame: np.ndarray,
        tracked_pedestrians: List[TrackedPedestrian],
        risk_assessments: List[RiskAssessment],
        intent_results: Dict[int, IntentResult],
        danger_zone_px: Optional[List[Tuple[int, int]]] = None,
        fps: float = 0.0,
        frame_index: int = 0,
        device: str = "cpu",
        frame_time_ms: float = 0.0
    ) -> np.ndarray:
        """
        Draw all annotations on a frame copy.

        Args:
            frame: Original BGR frame (not modified).
            tracked_pedestrians: Currently tracked pedestrians.
            risk_assessments: Risk assessments per pedestrian.
            intent_results: Intent analysis results.
            danger_zone_px: Danger zone polygon in pixel coords.
            fps: Current FPS.
            frame_index: Current frame index.
            device: Inference device name.
            frame_time_ms: Frame processing time in ms.

        Returns:
            Annotated frame copy.
        """
        # Étape 0 : Vérifie la validité de l'image et travaille sur une copie (ne modifie jamais l'originale)
        if frame is None or frame.size == 0:
            return frame if frame is not None else np.zeros((100, 100, 3), dtype=np.uint8)

        vis = frame.copy()

        # Indexe rapidement l'évaluation de risque de chaque piéton par son track_id
        risk_map: Dict[int, RiskAssessment] = {
            a.track_id: a for a in risk_assessments
        }

        # Étape 1 : Dessine le trapèze semi-transparent de la zone de danger
        if self.show_danger_zone and danger_zone_px and len(danger_zone_px) >= 3:
            self._draw_danger_zone(vis, danger_zone_px)

        # Étape 2 : Dessine uniquement les piétons présents sur l'image courante (évite les boîtes fantômes)
        current_peds = [p for p in tracked_pedestrians if p.last_seen_frame == frame_index]
        for ped in current_peds:
            risk = risk_map.get(ped.track_id)
            intent = intent_results.get(ped.track_id)
            self._draw_pedestrian(vis, ped, risk, intent)

        # Étape 3 : Affiche le bandeau rouge d'urgence en haut si au moins un piéton est en risque HIGH
        current_track_ids = {p.track_id for p in current_peds}
        high_risks = [a for a in risk_assessments if a.track_id in current_track_ids and a.risk_level == RiskLevel.HIGH]
        if high_risks:
            self._draw_alert_banner(vis, len(high_risks))

        # Étape 4 : Affiche le panneau d'information (FPS, numéro de frame, latence, compteurs)
        self._draw_hud(vis, fps, frame_index, device, frame_time_ms,
                       len(current_peds), len(high_risks))

        return vis

    # Dessine le couloir trapézoïdal semi-transparent et son badge 'ZONE DE DANGER'.
    def _draw_danger_zone(
        self,
        frame: np.ndarray,
        polygon: List[Tuple[int, int]]
    ) -> None:
        """Draw semi-transparent danger zone polygon with crisp ADAS styling."""
        # Étape 1 : Convertit les sommets du polygone en tableau d'entiers OpenCV
        pts = np.array(polygon, dtype=np.int32)

        # Étape 2 : Remplit la zone en semi-transparence via une copie superposée (alpha blending)
        overlay = frame.copy()
        cv2.fillPoly(overlay, [pts], DANGER_ZONE_COLOR)
        cv2.addWeighted(overlay, DANGER_ZONE_FILL_ALPHA, frame,
                        1 - DANGER_ZONE_FILL_ALPHA, 0, frame)

        # Étape 3 : Trace le contour lissé (anti-aliasing) du trapèze
        cv2.polylines(frame, [pts], True, DANGER_ZONE_COLOR, 2, cv2.LINE_AA)

        # Étape 4 : Dessine le badge "ZONE DE DANGER" centré en haut du couloir
        top_y = int(np.min(pts[:, 1]))
        centroid_x = int(np.mean(pts[:, 0]))
        label = "ZONE DE DANGER"
        (tw, th), _ = cv2.getTextSize(label, self._font, 0.55, 2)
        lx = max(6, centroid_x - tw // 2)
        ly = max(th + 10, top_y + th + 12)
        cv2.rectangle(frame, (lx - 6, ly - th - 5), (lx + tw + 6, ly + 5), (15, 23, 42), -1)
        cv2.rectangle(frame, (lx - 6, ly - th - 5), (lx + tw + 6, ly + 5), DANGER_ZONE_COLOR, 1)
        cv2.putText(frame, label, (lx, ly),
                    self._font, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

    # Dessine la boîte colorée, l'étiquette complète, la barre MiDaS et la flèche de mouvement.
    def _draw_pedestrian(
        self,
        frame: np.ndarray,
        ped: TrackedPedestrian,
        risk: Optional[RiskAssessment],
        intent: Optional[IntentResult]
    ) -> None:
        """Draw all annotations for a single pedestrian."""
        # Étape 1 : Récupère les coordonnées entières du rectangle [x1, y1, x2, y2]
        bbox = ped.bbox
        x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])

        # Étape 2 : Choisit la couleur selon le niveau de risque (Vert / Orange / Rouge)
        risk_level = risk.risk_level if risk else RiskLevel.LOW
        color = COLORS.get(risk_level, (0, 200, 0))

        # Étape 3 : Dessine la boîte englobante autour du piéton
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, self.thickness)

        # Étape 4 : Construit l'étiquette (ID ByteTrack + Catégorie TinyCLIP + Confiance + Risque + Distance + TTC)
        cat = getattr(ped, "category", "INCONNU")
        if risk and getattr(risk, "pedestrian_category", "INCONNU") != "INCONNU":
            cat = risk.pedestrian_category

        label_parts = [f"ID:{ped.track_id}"]
        if cat == "ENFANT":
            label_parts.append("[ENFANT!]")
        elif cat in ("HOMME", "FEMME"):
            label_parts.append(f"[{cat}]")
        label_parts.append(f"{ped.confidence:.2f}")

        if risk:
            label_parts.append(risk.risk_level.value)
            if risk.distance_meters is not None:
                label_parts.append(f"{risk.distance_meters:.1f}m")
            if risk.ttc_seconds is not None and risk.ttc_confidence > 0.3:
                label_parts.append(f"TTC:{risk.ttc_seconds:.1f}s*")

        label = " | ".join(label_parts)
        label_y = max(y1 - 8, 15)

        # Étape 5 : Dessine le fond sombre puis le texte lisible au-dessus de la boîte
        (text_w, text_h), _ = cv2.getTextSize(label, self._font, self.font_scale, 1)
        cv2.rectangle(frame, (x1, label_y - text_h - 4),
                      (x1 + text_w + 4, label_y + 4), INFO_BG_COLOR, -1)
        cv2.putText(frame, label, (x1 + 2, label_y),
                    self._font, self.font_scale, color, 1)

        # Étape 6 : Trace le squelette si le modèle fournit des keypoints
        if self.show_skeleton and ped.keypoints is not None:
            self._draw_skeleton(frame, ped.keypoints, color)

        # Étape 7 : Trace la barre verticale de profondeur MiDaS à droite du rectangle
        if self.show_depth_indicator and risk and risk.relative_depth is not None:
            self._draw_depth_bar(frame, x2 + 4, y1, y2, risk.relative_depth)

        # Étape 8 : Affiche l'état d'intention et la vitesse sous la boîte (mode debug uniquement)
        if intent and self.show_debug:
            intent_label = f"{intent.state.value} spd:{intent.speed:.1f}"
            cv2.putText(frame, intent_label, (x1, y2 + 15),
                        self._font, 0.4, color, 1)

        # Étape 9 : Dessine la flèche de direction du mouvement (si vitesse > 3 px/frame)
        if intent and intent.speed > 3.0:
            cx, cy = int(ped.center[0]), int(ped.center[1])
            arrow_len = min(40, int(intent.speed * 3))
            import math
            # Projette la direction (angle en degrés) en coordonnées de fin de flèche
            end_x = cx + int(arrow_len * math.cos(math.radians(intent.direction_degrees)))
            end_y = cy + int(arrow_len * math.sin(math.radians(intent.direction_degrees)))
            cv2.arrowedLine(frame, (cx, cy), (end_x, end_y), color, 2, tipLength=0.3)

    # Trace les segments et points clés articulaires (squelette COCO) si disponibles.
    def _draw_skeleton(
        self,
        frame: np.ndarray,
        keypoints: np.ndarray,
        color: Tuple[int, int, int]
    ) -> None:
        """Draw pose skeleton connections and keypoint dots."""
        if keypoints is None or len(keypoints) == 0:
            return

        # Draw connections
        for i, j in SKELETON_CONNECTIONS:
            if i >= len(keypoints) or j >= len(keypoints):
                continue
            kp1 = keypoints[i]
            kp2 = keypoints[j]

            # Check confidence
            conf1 = kp1[2] if len(kp1) > 2 else 1.0
            conf2 = kp2[2] if len(kp2) > 2 else 1.0

            if conf1 < 0.3 or conf2 < 0.3:
                continue

            pt1 = (int(kp1[0]), int(kp1[1]))
            pt2 = (int(kp2[0]), int(kp2[1]))

            if pt1[0] <= 0 and pt1[1] <= 0:
                continue
            if pt2[0] <= 0 and pt2[1] <= 0:
                continue

            cv2.line(frame, pt1, pt2, SKELETON_COLOR, 1)

        # Draw keypoints
        for kp in keypoints:
            conf = kp[2] if len(kp) > 2 else 1.0
            if conf < 0.3:
                continue
            pt = (int(kp[0]), int(kp[1]))
            if pt[0] <= 0 and pt[1] <= 0:
                continue
            cv2.circle(frame, pt, 3, color, -1)

    # Affiche une barre verticale indiquant la proximité relative MiDaS à droite de la boîte.
    def _draw_depth_bar(
        self,
        frame: np.ndarray,
        x: int, y1: int, y2: int,
        relative_depth: float
    ) -> None:
        """Draw a vertical depth indicator bar."""
        bar_w = 8
        bar_h = y2 - y1
        if bar_h <= 0:
            return

        fill_h = int(bar_h * max(0.0, min(1.0, relative_depth)))

        # Background
        cv2.rectangle(frame, (x, y1), (x + bar_w, y2), (80, 80, 80), -1)

        # Fill (green=far, red=close)
        fill_color = (
            int(255 * relative_depth),
            0,
            int(255 * (1 - relative_depth))
        )
        cv2.rectangle(frame, (x, y2 - fill_h), (x + bar_w, y2), fill_color, -1)

        # Border
        cv2.rectangle(frame, (x, y1), (x + bar_w, y2), (150, 150, 150), 1)

    # Affiche le bandeau rouge d'alerte critique en haut de l'image vidéo.
    def _draw_alert_banner(self, frame: np.ndarray, count: int) -> None:
        """Draw a HIGH RISK alert banner at the top of the frame."""
        h, w = frame.shape[:2]
        banner_h = 40

        # Red semi-transparent banner
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, banner_h), (0, 0, 200), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        text = f"⚠ HIGH RISK — {count} pedestrian(s) in danger"
        cv2.putText(frame, text, (w // 2 - 200, 28),
                    self._font, 0.7, (255, 255, 255), 2)

    # Affiche l'encadré de statut en bas à gauche (FPS, frame, latence, piétons, alertes).
    def _draw_hud(
        self,
        frame: np.ndarray,
        fps: float,
        frame_index: int,
        device: str,
        frame_time_ms: float,
        pedestrian_count: int,
        high_risk_count: int
    ) -> None:
        """Draw heads-up display with performance and status info."""
        h, w = frame.shape[:2]
        y_offset = h - 80

        # Background panel
        cv2.rectangle(frame, (5, y_offset), (300, h - 5), INFO_BG_COLOR, -1)
        cv2.rectangle(frame, (5, y_offset), (300, h - 5), (100, 100, 100), 1)

        lines = [
            f"FPS: {fps:.1f} | Frame: {frame_index} | {frame_time_ms:.0f}ms",
            f"Device: {device} | Peds: {pedestrian_count} | Alerts: {high_risk_count}",
            "PRADAS v1.0 — Research Prototype"
        ]

        for i, line in enumerate(lines):
            cv2.putText(frame, line, (10, y_offset + 18 + i * 20),
                        self._font, 0.4, INFO_COLOR, 1)
