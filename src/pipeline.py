"""
PRADAS — Pipeline Central d'Orchestration (pipeline.py).

Rôle : Chef d'orchestre du système PRADAS. Initialise tous les modules IA une
seule fois au démarrage, puis traite chaque image vidéo dans un ordre strict en
8 étapes : rehaussement nuit, détection YOLO (passe unique avec ByteTrack),
suivi multi-objets, classification TinyCLIP, profondeur MiDaS + distance Sténopé
(avec cache sur CPU), analyse de zone de danger, évaluation du risque/TTC,
rendu graphique et publication des alertes (WebSocket).
"""

import os
import sys
import time
import cv2
import numpy as np
from typing import Dict, List, Optional

from config.settings import Settings, get_settings
from src.vision_enhancer import VisionEnhancer
from src.detector_pose import PedestrianDetectorPose, PedestrianDetection
from src.tracker import PedestrianTracker, TrackedPedestrian
from src.attribute_classifier import PedestrianAttributeClassifier, PedestrianAttribute
from src.depth_estimator import MiDaSDepthEstimator
from src.intent_analyzer import PedestrianIntentAnalyzer, IntentResult
from src.risk_ttc_engine import PedestrianRiskEngine, RiskAssessment
from src.visualization import FrameVisualizer
from utils.performance import PerformanceMonitor
from utils.logging_config import setup_logging, get_logger

logger = get_logger("pipeline")


class PedestrianRiskPipeline:
    """
    Central orchestrator for the PRADAS system.

    Manages the full processing pipeline from video input to annotated
    output with risk assessments.
    """

    # Initialise la configuration globale et prépare tous les emplacements de modules IA.
    def __init__(self, settings: Optional[Settings] = None):
        """
        Args:
            settings: System configuration. Uses defaults if None.
        """
        self.settings = settings or get_settings()
        self._device = self.settings.resolve_device()

        # Initialize logging
        setup_logging(level=self.settings.log_level)

        # Modules (initialized lazily)
        self._enhancer: Optional[VisionEnhancer] = None
        self._detector: Optional[PedestrianDetectorPose] = None
        self._tracker: Optional[PedestrianTracker] = None
        self._attribute_classifier: Optional[PedestrianAttributeClassifier] = None
        self._depth_estimator: Optional[MiDaSDepthEstimator] = None
        self._intent_analyzer: Optional[PedestrianIntentAnalyzer] = None
        self._risk_engine: Optional[PedestrianRiskEngine] = None
        self._visualizer: Optional[FrameVisualizer] = None
        self._perf_monitor: Optional[PerformanceMonitor] = None

        # Video I/O
        self._cap: Optional[cv2.VideoCapture] = None
        self._writer: Optional[cv2.VideoWriter] = None
        self._frame_index: int = 0
        self._frame_width: int = 0
        self._frame_height: int = 0

        # State
        self._models_initialized: bool = False
        self._running: bool = False
        self._last_depth_map: Optional[np.ndarray] = None
        self._depth_frame_counter: int = 0

        # Event callback for WebSocket publication
        self._event_callback = None

        logger.info(f"Pipeline created: device={self._device}")

    # Enregistre la fonction de rappel utilisée pour publier les alertes (ex. WebSocket).
    def set_event_callback(self, callback) -> None:
        """
        Set callback for publishing risk events (e.g., to WebSocket).

        Args:
            callback: Callable that accepts a dict (risk event message).
        """
        self._event_callback = callback

    # Charge une seule fois tous les modules IA (Enhancer, YOLO, ByteTrack, TinyCLIP, MiDaS).
    def initialize_models(self) -> bool:
        """
        Initialize all AI models and processing modules.

        Models are loaded ONCE here, not per frame.

        Returns:
            True if all critical models initialized successfully.
        """
        logger.info("=" * 60)
        logger.info("Initializing PRADAS models...")
        logger.info(f"Device: {self._device}")
        logger.info("=" * 60)

        success = True

        # 1. Vision enhancer (always available, lightweight)
        try:
            self._enhancer = VisionEnhancer(self.settings.night_enhancement)
            logger.info("✓ Vision enhancer ready.")
        except Exception as e:
            logger.error(f"✗ Vision enhancer failed: {e}")
            success = False

        # 2. Pedestrian detector + pose
        try:
            self._detector = PedestrianDetectorPose(self.settings.detection)
            if not self._detector.initialize(self._device):
                logger.error("✗ Detector initialization returned False.")
                success = False
            else:
                logger.info("✓ Pedestrian detector ready.")
        except Exception as e:
            logger.error(f"✗ Detector failed: {e}")
            success = False

        # 3. Tracker
        try:
            self._tracker = PedestrianTracker(
                self.settings.tracking,
                device=self._device,
                imgsz=self.settings.detection.imgsz
            )
            if self._detector and self._detector._model:
                self._tracker.set_model(self._detector._model)
            logger.info("✓ Tracker ready.")
        except Exception as e:
            logger.error(f"✗ Tracker failed: {e}")
            success = False

        # 3b. Stage-2 Attribute classifier (Homme / Femme / Enfant)
        try:
            if self.settings.attributes.enabled:
                self._attribute_classifier = PedestrianAttributeClassifier(
                    self.settings.attributes
                )
                if self._attribute_classifier.initialize(self._device):
                    logger.info("✓ Attribute classifier ready.")
                else:
                    logger.warning("⚠ Attribute classifier failed to initialize. Continuing without Stage-2 categories.")
            else:
                logger.info("Attribute classifier disabled in config.")
        except Exception as e:
            logger.warning(f"⚠ Attribute classifier unavailable: {e}")
            self._attribute_classifier = None

        # 4. Depth estimator
        try:
            self._depth_estimator = MiDaSDepthEstimator(self.settings.depth)
            if not self._depth_estimator.initialize(self._device):
                logger.warning("⚠ Depth estimator failed to load. "
                               "Depth features will be disabled.")
                self._depth_estimator = None
            else:
                logger.info("✓ Depth estimator ready.")
        except Exception as e:
            logger.warning(f"⚠ Depth estimator unavailable: {e}")
            self._depth_estimator = None

        # 5. Risk engine
        try:
            self._risk_engine = PedestrianRiskEngine(
                self.settings.risk, self.settings.danger_zone
            )
            logger.info("✓ Risk engine ready.")
        except Exception as e:
            logger.error(f"✗ Risk engine failed: {e}")
            success = False

        # 6. Visualizer
        try:
            self._visualizer = FrameVisualizer()
            logger.info("✓ Visualizer ready.")
        except Exception as e:
            logger.error(f"✗ Visualizer failed: {e}")
            success = False

        # 7. Performance monitor
        self._perf_monitor = PerformanceMonitor()

        self._models_initialized = success
        logger.info(f"Model initialization {'COMPLETE' if success else 'INCOMPLETE'}.")
        return success

    # Ouvre une source vidéo (fichier MP4, dossier MOT17, webcam ou flux RTSP).
    def open_video_source(self, source: Optional[str] = None) -> bool:
        """
        Open the video source (file, webcam, or RTSP).

        Args:
            source: Video source. If None, uses config value.
                Can be a file path, camera index (as string), or RTSP URL.

        Returns:
            True if the video source was opened successfully.
        """
        src = source or self.settings.video.source

        # Handle directory containing image sequences (such as MOT17 datasets)
        if os.path.isdir(src):
            img_dir = os.path.join(src, "img1") if os.path.isdir(os.path.join(src, "img1")) else src
            sample_file = os.path.join(img_dir, "000001.jpg")
            if os.path.exists(sample_file):
                src = os.path.join(img_dir, "%06d.jpg")
                logger.info(f"Detected MOT sequence directory, resolved to pattern: {src}")

        # Try to parse as camera index
        try:
            cam_idx = int(src)
            self._cap = cv2.VideoCapture(cam_idx)
            logger.info(f"Opening camera index: {cam_idx}")
        except ValueError:
            # File path, pattern (%06d.jpg), or RTSP URL
            if not os.path.exists(src) and not src.startswith("rtsp") and "%" not in src:
                logger.error(f"Video source not found: {src}")
                return False
            self._cap = cv2.VideoCapture(src)
            logger.info(f"Opening video source: {src}")

        if not self._cap.isOpened():
            logger.error(f"Failed to open video source: {src}")
            return False

        self._frame_width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._frame_height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = self._cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

        logger.info(f"Video: {self._frame_width}x{self._frame_height} @ {fps:.1f} FPS, "
                    f"~{total_frames} frames")

        # Initialize intent analyzer with frame dimensions
        self._intent_analyzer = PedestrianIntentAnalyzer(
            danger_zone_config=self.settings.danger_zone,
            frame_width=self._frame_width,
            frame_height=self._frame_height
        )

        # Open output video writer if configured
        output_path = self.settings.video.output_path
        if output_path:
            self._setup_video_writer(output_path, fps)

        return True

    # Configure l'enregistrement de la vidéo annotée au bon framerate temps réel.
    def _setup_video_writer(self, output_path: str, fps: float) -> None:
        """Set up output video writer with correct real-time playback framerate."""
        try:
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*self.settings.video.output_codec)
            frame_skip = max(1, self.settings.video.frame_skip)
            effective_fps = (self.settings.video.output_fps or fps) / frame_skip

            self._writer = cv2.VideoWriter(
                output_path, fourcc,
                effective_fps,
                (self._frame_width, self._frame_height)
            )
            if self._writer.isOpened():
                logger.info(f"Output video: {output_path} ({effective_fps:.1f} FPS, 1.0x real-time speed)")
            else:
                logger.warning(f"Failed to create video writer: {output_path}")
                self._writer = None
        except Exception as e:
            logger.error(f"Video writer setup error: {e}")
            self._writer = None

    # Exécute les 8 étapes complètes du pipeline sur une seule image et renvoie l'image annotée.
    def process_frame(
        self,
        frame: np.ndarray,
        frame_index: Optional[int] = None
    ) -> tuple:
        """
        Process a single frame through the full pipeline.

        Args:
            frame: BGR input frame.
            frame_index: Optional frame index override. If None, auto-increments self._frame_index.

        Returns:
            Tuple of (annotated_frame, risk_assessments, frame_index).
        """
        if frame is None or frame.size == 0:
            return frame, [], self._frame_index

        if frame_index is not None:
            self._frame_index = frame_index
        else:
            self._frame_index += 1

        self._perf_monitor.start_frame()
        timestamp = time.time()

        # Étape 1 : Rehaussement nocturne automatique (Gamma + CLAHE uniquement si image sombre)
        with self._perf_monitor.stage("enhancement"):
            if self._enhancer:
                frame = self._enhancer.enhance(frame)

        # Étape 2 : Détection YOLO (évite un double appel YOLO quand ByteTrack exécute déjà la passe unique)
        tracker_runs_yolo = bool(
            self._tracker
            and getattr(self._tracker, "_use_yolo_track", False)
            and getattr(self._tracker, "_model", None) is not None
        )
        with self._perf_monitor.stage("detection"):
            detections = []
            if not tracker_runs_yolo and self._detector and self._detector.is_initialized:
                detections = self._detector.detect(frame, self._frame_index)

        # Étape 3 : Suivi multi-objets ByteTrack (conserve un track_id unique par piéton)
        with self._perf_monitor.stage("tracking"):
            tracked: List[TrackedPedestrian] = []
            if self._tracker:
                tracked = self._tracker.update(
                    frame, detections, self._frame_index, timestamp
                )

        # Étape 3b : Classification sémantique en cascade (TinyCLIP : Homme / Femme / Enfant)
        attributes: Dict[int, PedestrianAttribute] = {}
        with self._perf_monitor.stage("attributes"):
            if (
                self.settings.attributes.enabled
                and self._attribute_classifier
                and self._attribute_classifier.is_initialized
            ):
                attributes = self._attribute_classifier.classify_tracked(
                    frame, tracked, self._frame_index
                )
                # Attache la catégorie et la hauteur adaptée à chaque piéton suivi
                for ped in tracked:
                    attr = attributes.get(ped.track_id)
                    if attr is not None:
                        ped.category = attr.category.value
                        ped.category_confidence = attr.confidence
                        ped.expected_height_m = attr.estimated_height_m

        # Étape 4 : Estimation de profondeur MiDaS + distance métrique (Sténopé adaptatif)
        depth_values: Dict[int, Optional[float]] = {}
        metric_distances: Dict[int, Optional[float]] = {}
        depth_map = None

        with self._perf_monitor.stage("depth"):
            if tracked and self._depth_estimator and self._depth_estimator.is_initialized:
                # Sur CPU, met en cache la carte MiDaS toutes les 4 images pour gagner en fluidité
                depth_interval = 4 if self._device == "cpu" else 1
                need_recompute = (
                    self._last_depth_map is None
                    or (self._depth_frame_counter % depth_interval == 0)
                    or self._last_depth_map.shape[:2] != frame.shape[:2]
                )
                if need_recompute:
                    depth_map = self._depth_estimator.estimate_depth(frame)
                    if depth_map is not None:
                        self._last_depth_map = depth_map
                else:
                    depth_map = self._last_depth_map
                self._depth_frame_counter += 1

                if depth_map is not None:
                    for ped in tracked:
                        rel_depth = self._depth_estimator.get_pedestrian_depth(
                            depth_map, ped.bbox
                        )
                        depth_values[ped.track_id] = rel_depth
                        # Stocke la profondeur relative dans l'historique du piéton
                        if rel_depth is not None:
                            ped.history.depths.append(rel_depth)
                        # Calcule la distance estimée en mètres (fusion Sténopé + MiDaS)
                        h_frame = frame.shape[0] if frame is not None else 720
                        metric_dist = self._depth_estimator.get_metric_distance(
                            rel_depth,
                            bbox=ped.bbox,
                            frame_height=h_frame,
                            expected_height_m=getattr(ped, "expected_height_m", None),
                        )
                        metric_distances[ped.track_id] = metric_dist

        # Étape 5 : Analyse d'intention & zone de danger (initialisation/redimensionnement auto pour le Cockpit Web)
        h_f, w_f = frame.shape[:2]
        if (
            self._intent_analyzer is None
            or self._frame_width != w_f
            or self._frame_height != h_f
        ):
            self._frame_width = w_f
            self._frame_height = h_f
            self._intent_analyzer = PedestrianIntentAnalyzer(
                danger_zone_config=self.settings.danger_zone,
                frame_width=w_f,
                frame_height=h_f,
            )

        intent_results: Dict[int, IntentResult] = {}
        with self._perf_monitor.stage("intent"):
            if self._intent_analyzer:
                intent_results = self._intent_analyzer.analyze(tracked)

        # Étape 6 : Évaluation du risque et calcul du TTC (+ priorité Enfant Euro NCAP)
        risk_assessments: List[RiskAssessment] = []
        with self._perf_monitor.stage("risk"):
            if self._risk_engine:
                risk_assessments = self._risk_engine.assess(
                    tracked, intent_results, depth_values, metric_distances,
                    self._frame_index,
                    time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    attributes=attributes,
                )

        # Étape 7 : Rendu graphique (boîtes, zone de danger, distance, TTC, flèche de mouvement, HUD)
        with self._perf_monitor.stage("visualization"):
            danger_zone_px = None
            danger_zone_far_m = None
            if self._intent_analyzer:
                danger_zone_px = self._intent_analyzer.danger_zone_pixels
                danger_zone_far_m = self._intent_analyzer.danger_zone_range_meters.get("far_m")

            annotated = frame
            if self._visualizer:
                annotated = self._visualizer.draw(
                    frame,
                    tracked,
                    risk_assessments,
                    intent_results,
                    danger_zone_px=danger_zone_px,
                    fps=self._perf_monitor.fps,
                    frame_index=self._frame_index,
                    device=self._device,
                    frame_time_ms=self._perf_monitor.frame_time_ms,
                    danger_zone_far_m=danger_zone_far_m,
                )

        # Étape 8 : Publication des alertes vers le callback (ex. WebSocket FastAPI)
        if self._event_callback and risk_assessments:
            alertable = self._risk_engine.get_alertable_assessments(risk_assessments) if self._risk_engine else []
            if alertable:
                event = {
                    "schema_version": "1.0",
                    "event_type": "pedestrian_risk_update",
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "frame_index": self._frame_index,
                    "pedestrians": [a.to_dict() for a in alertable]
                }
                try:
                    self._event_callback(event)
                except Exception as e:
                    logger.debug(f"Event callback error: {e}")

        frame_time = self._perf_monitor.end_frame()
        self._perf_monitor.log_summary(interval_frames=100)

        return annotated, risk_assessments, self._frame_index

    # Boucle principale de lecture vidéo en mode autonome/CLI jusqu'à la fin ou arrêt utilisateur.
    def run(
        self,
        source: Optional[str] = None,
        headless: bool = False,
        max_frames: Optional[int] = None
    ) -> None:
        """
        Run the full pipeline loop.

        Args:
            source: Video source override.
            headless: If True, don't show display window.
            max_frames: Maximum frames to process (None = unlimited).
        """
        if not self._models_initialized:
            logger.info("Models not initialized. Initializing now...")
            if not self.initialize_models():
                logger.error("Model initialization failed. Cannot run pipeline.")
                return

        if not self.open_video_source(source):
            logger.error("Failed to open video source. Cannot run pipeline.")
            return

        self._running = True
        self._frame_index = 0
        self._last_depth_map = None
        self._depth_frame_counter = 0
        raw_frame_idx = 0
        frame_skip = max(1, self.settings.video.frame_skip)

        logger.info("=" * 60)
        logger.info("PRADAS Pipeline STARTING")
        logger.info(f"  Source: {source or self.settings.video.source}")
        logger.info(f"  Device: {self._device}")
        logger.info(f"  Display: {not headless}")
        logger.info(f"  Frame skip: {frame_skip}")
        logger.info("  Press 'q' to quit (if display is enabled)")
        logger.info("=" * 60)

        try:
            while self._running:
                ret, frame = self._cap.read()
                if not ret or frame is None:
                    logger.info("End of video stream.")
                    break

                raw_frame_idx += 1

                # Frame skipping
                if frame_skip > 1 and (raw_frame_idx % frame_skip) != 0:
                    continue

                # Max frames limit
                if max_frames and raw_frame_idx > max_frames:
                    logger.info(f"Reached max_frames limit: {max_frames}")
                    break

                # Process frame
                annotated, assessments, _ = self.process_frame(frame, frame_index=raw_frame_idx)

                # Write output video
                if self._writer and annotated is not None:
                    self._writer.write(annotated)

                # Display
                if not headless and annotated is not None:
                    cv2.imshow("PRADAS - Pedestrian Risk Assessment", annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q') or key == 27:  # q or ESC
                        logger.info("User requested quit.")
                        break

        except KeyboardInterrupt:
            logger.info("Pipeline interrupted by user (Ctrl+C).")
        except Exception as e:
            logger.error(f"Pipeline error: {e}", exc_info=True)
        finally:
            self.cleanup()

    # Libère proprement la caméra, le writer vidéo et les fenêtres OpenCV.
    def cleanup(self) -> None:
        """Release all resources gracefully."""
        self._running = False
        logger.info("Cleaning up pipeline resources...")

        if self._cap and self._cap.isOpened():
            self._cap.release()
            logger.info("Video capture released.")

        if self._writer and self._writer.isOpened():
            self._writer.release()
            logger.info("Video writer released.")

        cv2.destroyAllWindows()

        if self._perf_monitor:
            logger.info("\n" + self._perf_monitor.get_summary())

        logger.info("Pipeline cleanup complete.")

    # Met à jour dynamiquement la géométrie de la zone de danger (ex. depuis le cockpit Web).
    def set_danger_zone_polygon(self, polygon_normalized) -> list:
        """Update danger zone polygon coordinates [0, 1] on settings and active analyzer."""
        from src.intent_analyzer import clamp_polygon_normalized

        cleaned = clamp_polygon_normalized(polygon_normalized)
        self.settings.danger_zone.polygon_normalized = cleaned
        if self._intent_analyzer is not None:
            return self._intent_analyzer.update_danger_zone_polygon(cleaned)
        return []

    # Réinitialise pistes, historique de risque, cache TinyCLIP et compteur entre deux sessions.
    def reset(self) -> None:
        """Reset all tracking and risk history between sessions or source switches."""
        self._frame_index = 0
        self._last_depth_map = None
        self._depth_frame_counter = 0
        if self._tracker:
            self._tracker.reset()
        if self._attribute_classifier:
            self._attribute_classifier.reset()
        if self._risk_engine:
            self._risk_engine._risk_history.clear()
            self._risk_engine._previous_risk.clear()
            self._risk_engine._last_alert_time.clear()
        if self._intent_analyzer and hasattr(self._intent_analyzer, '_intent_cache'):
            self._intent_analyzer._intent_cache.clear()
        if self._detector and hasattr(self._detector, '_model') and self._detector._model is not None:
            model = self._detector._model
            if hasattr(model, 'predictor') and model.predictor is not None:
                if hasattr(model.predictor, 'trackers'):
                    model.predictor.trackers.clear()
        logger.info("Pipeline state and tracks fully reset.")

    # Indique si la boucle principale du pipeline est en cours d'exécution.
    @property
    def is_running(self) -> bool:
        """Whether the pipeline is currently running."""
        return self._running

    # Indique si tous les modèles critiques ont été initialisés.
    @property
    def models_initialized(self) -> bool:
        """Whether models have been initialized."""
        return self._models_initialized

    # Renvoie l'index total de la dernière frame traitée.
    @property
    def frame_count(self) -> int:
        """Total frames processed."""
        return self._frame_index
