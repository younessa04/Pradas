"""
PRADAS — Service d'arrière-plan pour le streaming vidéo temps réel et la télémétrie WebSocket (pipeline_service.py).

Rôle global :
    Ce module orchestre l'exécution du pipeline d'IA (`PedestrianRiskPipeline`)
    dans un thread Python séparé afin de découpler totalement les calculs lourds
    (YOLO26s, ByteTrack, TinyCLIP, MiDaS, calcul de risque/TTC) du serveur web FastAPI.

Pourquoi ce découplage est essentiel :
    - Si l'inférence tournait directement dans les routes FastAPI, le serveur web
      serait figé pendant chaque image et ne pourrait plus répondre aux clients.
    - Ici, un thread dédié produit en continu la dernière image JPEG (`_latest_jpeg`)
      et pousse la télémétrie JSON vers la boucle `asyncio` via WebSocket, pendant
      que FastAPI reste fluide à tout instant.
"""

import asyncio
import json
import os
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Any

import cv2
import numpy as np

from config.settings import DangerZoneConfig, Settings, get_settings
from src.intent_analyzer import clamp_polygon_normalized, compute_danger_zone_metrics
from src.pipeline import PedestrianRiskPipeline
from utils.logging_config import get_logger

logger = get_logger("pipeline_service")

DEFAULT_DANGER_ZONE = [[round(float(x), 4), round(float(y), 4)] for x, y in DangerZoneConfig().polygon_normalized]
DANGER_ZONES_FILE = Path(__file__).resolve().parent.parent / "config" / "danger_zones.json"


class PipelineService:
    """
    Service singleton contrôlant le cycle de vie du traitement vidéo en direct
    et la diffusion simultanée vers le flux MJPEG et le canal WebSocket.
    """

    def __init__(self):
        """Initialise les mécanismes de synchronisation (verrou/événement) et l'état interne."""
        # Verrou mutex protégeant les variables partagées entre le thread IA et les requêtes FastAPI
        self._lock = threading.Lock()
        # Référence vers le thread d'arrière-plan actif
        self._thread: Optional[threading.Thread] = None
        # Drapeau thread-safe utilisé pour demander proprement l'arrêt de la boucle vidéo
        self._stop_event = threading.Event()
        # Instance mise en cache du pipeline IA (évite de recharger les modèles à chaque clic)
        self._pipeline: Optional[PedestrianRiskPipeline] = None

        # Indicateurs d'état et métriques exposées au tableau de bord
        self._is_running = False
        self._current_source = "0"
        self._current_model = "models/best_v3.pt"
        self._fps = 0.0
        self._frame_index = 0
        self._total_frames = 0
        self._highest_risk = "NONE"
        self._lowest_ttc: Optional[float] = None
        self._simulated_speed_kmh = 0.0

        # Dernière trame JPEG encodée et dernier paquet télémétrique produit
        self._latest_jpeg: Optional[bytes] = None
        self._latest_telemetry: Dict[str, Any] = {}
        self._danger_zones_by_source: Dict[str, List[List[float]]] = self._load_saved_danger_zones()
        # Références injectées au démarrage par FastAPI pour la diffusion WebSocket inter-threads
        self._ws_manager = None
        self._asyncio_loop: Optional[asyncio.AbstractEventLoop] = None

        # Image d'attente (HUD standby) générée une seule fois au démarrage
        self._standby_jpeg = self._create_standby_frame()

    @staticmethod
    def _normalize_source_key(source: str) -> str:
        """Normalise l'identifiant de source vidéo (slashs unifiés) comme clé de stockage."""
        return (source or "0").replace("\\", "/").strip()

    @staticmethod
    def _load_saved_danger_zones() -> Dict[str, List[List[float]]]:
        """Charge depuis config/danger_zones.json les zones de danger enregistrées par vidéo."""
        if not DANGER_ZONES_FILE.exists():
            return {}
        try:
            raw = json.loads(DANGER_ZONES_FILE.read_text(encoding="utf-8"))
            zones: Dict[str, List[List[float]]] = {}
            if isinstance(raw, dict):
                for k, v in raw.items():
                    if isinstance(v, list) and len(v) >= 3:
                        cleaned = clamp_polygon_normalized(v)
                        zones[str(k)] = [[round(x, 4), round(y, 4)] for x, y in cleaned]
            return zones
        except Exception as e:
            logger.warning(f"Failed to load saved danger zones: {e}")
            return {}

    def _persist_danger_zones(self) -> None:
        """Sauvegarde sur disque la carte des zones de danger par vidéo."""
        try:
            DANGER_ZONES_FILE.parent.mkdir(parents=True, exist_ok=True)
            DANGER_ZONES_FILE.write_text(
                json.dumps(self._danger_zones_by_source, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception as e:
            logger.warning(f"Failed to save danger zones: {e}")

    def get_danger_zones(self) -> Dict[str, Any]:
        """Retourne le polygone par défaut et la carte des polygones sauvegardés par vidéo."""
        with self._lock:
            return {
                "default": [list(pt) for pt in DEFAULT_DANGER_ZONE],
                "default_range_m": compute_danger_zone_metrics(DEFAULT_DANGER_ZONE),
                "zones": {k: [list(pt) for pt in v] for k, v in self._danger_zones_by_source.items()},
            }

    def get_danger_zone_for_source(self, source: str) -> List[List[float]]:
        """Retourne le polygone sauvegardé pour une source donnée, ou le polygone par défaut."""
        key = self._normalize_source_key(source)
        with self._lock:
            saved = self._danger_zones_by_source.get(key)
            return [list(pt) for pt in saved] if saved else [list(pt) for pt in DEFAULT_DANGER_ZONE]

    def update_danger_zone(
        self,
        polygon_normalized: Optional[List[List[float]]] = None,
        show_danger_zone: Optional[bool] = None,
        source: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Met à jour en direct (et sauvegarde par source vidéo) la géométrie et/ou la visibilité
        du couloir de danger sans redémarrer le pipeline.
        """
        target_source = self._normalize_source_key(source or self._current_source)
        cleaned_list: Optional[List[List[float]]] = None
        cleaned_tuples: Optional[List[tuple]] = None

        if polygon_normalized is not None:
            cleaned_tuples = clamp_polygon_normalized(polygon_normalized)
            cleaned_list = [[round(x, 4), round(y, 4)] for x, y in cleaned_tuples]

        with self._lock:
            if cleaned_list is not None:
                self._danger_zones_by_source[target_source] = cleaned_list
                self._persist_danger_zones()

            is_active_source = (source is None) or (target_source == self._normalize_source_key(self._current_source))
            if self._pipeline is not None and is_active_source:
                if cleaned_tuples is not None:
                    self._pipeline.set_danger_zone_polygon(cleaned_tuples)
                if show_danger_zone is not None and getattr(self._pipeline, "_visualizer", None) is not None:
                    self._pipeline._visualizer.show_danger_zone = bool(show_danger_zone)

            active_poly = self._danger_zones_by_source.get(target_source, DEFAULT_DANGER_ZONE)

        return {
            "success": True,
            "source": target_source,
            "polygon_normalized": [list(pt) for pt in active_poly],
            "danger_zone_range_m": compute_danger_zone_metrics(active_poly),
            "show_danger_zone": show_danger_zone,
        }

    def reset_danger_zone(self, source: str) -> Dict[str, Any]:
        """Réinitialise la zone de danger d'une source vidéo aux valeurs par défaut."""
        key = self._normalize_source_key(source or self._current_source)
        with self._lock:
            self._danger_zones_by_source.pop(key, None)
            self._persist_danger_zones()
            if self._pipeline is not None and self._normalize_source_key(self._current_source) == key:
                default_tuples = [(float(x), float(y)) for x, y in DEFAULT_DANGER_ZONE]
                self._pipeline.set_danger_zone_polygon(default_tuples)

        return {
            "success": True,
            "source": key,
            "polygon_normalized": [list(pt) for pt in DEFAULT_DANGER_ZONE],
            "danger_zone_range_m": compute_danger_zone_metrics(DEFAULT_DANGER_ZONE),
        }

    def set_ws_manager(self, ws_manager) -> None:
        """Enregistre le WebSocketManager utilisé pour diffuser les alertes JSON aux navigateurs."""
        self._ws_manager = ws_manager

    def set_asyncio_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Enregistre la boucle événementielle asyncio de FastAPI pour exécuter `broadcast()` depuis un autre thread."""
        self._asyncio_loop = loop

    @property
    def is_running(self) -> bool:
        """Retourne True si le thread d'analyse vidéo est actuellement en cours d'exécution."""
        return self._is_running

    def get_status(self) -> Dict[str, Any]:
        """
        Retourne de manière thread-safe un instantané complet de l'état du service
        (source active, modèle, FPS, index de trame, pire risque, TTC minimal et vitesse).
        """
        with self._lock:
            return {
                "running": self._is_running,
                "source": self._current_source,
                "model": self._current_model,
                "fps": round(self._fps, 1),
                "frame_index": self._frame_index,
                "total_frames": self._total_frames,
                "highest_risk": self._highest_risk,
                "lowest_ttc": round(self._lowest_ttc, 2) if self._lowest_ttc else None,
                "speed_kmh": round(self._simulated_speed_kmh, 1),
            }

    def list_sources(self) -> List[Dict[str, str]]:
        """
        Construit la liste des entrées vidéo sélectionnables dans le cockpit :
        la webcam locale ('0') suivie de tous les fichiers .mp4 présents dans `data/input/`.
        """
        # Source par défaut : webcam principale du PC (index OpenCV 0)
        sources = [
            {"id": "0", "name": "📷 Caméra WebCam PC (Index 0)", "type": "webcam"}
        ]

        # Parcours automatique du dossier data/input pour proposer les séquences de test (ex. MOT17)
        root = Path(__file__).resolve().parent.parent
        input_dir = root / "data" / "input"
        if input_dir.exists():
            for f in sorted(input_dir.glob("*.mp4")):
                sources.append({
                    "id": str(f.relative_to(root)).replace("\\", "/"),
                    "name": f"🎬 {f.stem} (Fichier Vidéo)",
                    "type": "video"
                })

        return sources

    def list_models(self) -> List[Dict[str, str]]:
        """
        Scanne le dossier `models/` afin d'exposer au cockpit les différentes générations
        de modèles entraînés (v3 YOLO26s, v2 YOLOv11s, v1 YOLOv8s) avec leurs performances.
        """
        root = Path(__file__).resolve().parent.parent
        models_dir = root / "models"
        available = []

        # Priorité 1 : Modèle final v3 (YOLO26s NMS-Free)
        if (models_dir / "best_v3.pt").exists():
            available.append({
                "id": "models/best_v3.pt",
                "name": "YOLO26s — best_v3.pt (CrowdHuman + MOT17 — Recommandé, 91.95% mAP)",
                "recommended": True
            })

        # Priorité 2 : Modèle v2 (YOLOv11s sur fusion CrowdHuman + MOT17)
        if (models_dir / "best_v2.pt").exists():
            available.append({
                "id": "models/best_v2.pt",
                "name": "YOLOv11s — best_v2.pt (CrowdHuman + MOT17, 90.09% mAP)",
                "recommended": not (models_dir / "best_v3.pt").exists()
            })

        # Priorité 3 : Modèle baseline v1 (YOLOv8s sur CrowdHuman seul)
        if (models_dir / "best.pt").exists():
            available.append({
                "id": "models/best.pt",
                "name": "YOLOv8s — best.pt (CrowdHuman seul, 86.80% mAP)",
                "recommended": False
            })

        # Solution de repli si aucun poids personnalisé n'est présent sur disque
        if not available:
            available.append({
                "id": "yolov8n-pose.pt",
                "name": "YOLOv8n Pose (COCO Baseline)",
                "recommended": False
            })

        return available

    def start(
        self,
        source: str = "0",
        model: str = "models/best_v3.pt",
        confidence: float = 0.25,
        imgsz: int = 960,
        frame_skip: int = 1,
        night_mode: str = "auto",
        loop_video: bool = True,
        enable_attributes: bool = True,
        show_danger_zone: bool = True,
        danger_zone_polygon: Optional[List[List[float]]] = None,
    ) -> bool:
        """
        Lance le pipeline d'inférence dans un thread daemon en arrière-plan.
        Retourne False si une session est déjà active afin d'éviter deux accès concurrents à la caméra.
        """
        with self._lock:
            # Protection contre les doubles clics / démarrages simultanés
            if self._is_running:
                logger.warning("Pipeline is already running.")
                return False

            # Réinitialise le signal d'arrêt et mémorise la configuration active
            self._stop_event.clear()
            self._current_source = source
            self._current_model = model

            if danger_zone_polygon is not None and len(danger_zone_polygon) >= 3:
                cleaned = clamp_polygon_normalized(danger_zone_polygon)
                key = self._normalize_source_key(source)
                self._danger_zones_by_source[key] = [[round(x, 4), round(y, 4)] for x, y in cleaned]
                self._persist_danger_zones()
                active_polygon = cleaned
            else:
                saved = self._danger_zones_by_source.get(self._normalize_source_key(source))
                active_polygon = (
                    [(float(x), float(y)) for x, y in saved]
                    if saved
                    else [(float(x), float(y)) for x, y in DEFAULT_DANGER_ZONE]
                )

            # Thread daemon : s'arrête automatiquement si le processus principal est tué
            self._thread = threading.Thread(
                target=self._run_loop,
                args=(
                    source, model, confidence, imgsz, frame_skip,
                    night_mode, loop_video, enable_attributes, show_danger_zone, active_polygon
                ),
                daemon=True,
                name="PRADAS-PipelineThread"
            )
            self._is_running = True
            self._thread.start()
            logger.info(f"Pipeline service started with source='{source}', model='{model}'")
            return True

    def stop(self) -> bool:
        """
        Effectue un arrêt coopératif du thread vidéo, remet à zéro les métriques et
        réinitialise le pipeline (nettoyage des tracks ByteTrack pour la prochaine session).
        """
        with self._lock:
            if not self._is_running:
                return True
            # Demande à la boucle while de _run_loop de sortir proprement
            self._stop_event.set()

        # Attend jusqu'à 3 secondes que le thread libère la caméra et termine son tour
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)

        # Remet à zéro l'état partagé et purge la mémoire du tracker (0 boîte fantôme)
        with self._lock:
            self._is_running = False
            self._highest_risk = "NONE"
            self._lowest_ttc = None
            self._simulated_speed_kmh = 0.0
            self._latest_jpeg = None
            if self._pipeline:
                self._pipeline.reset()
            logger.info("Pipeline service stopped.")
        return True

    def get_latest_frame_bytes(self) -> bytes:
        """
        Retourne les octets JPEG de la dernière trame traitée si le système est actif,
        ou l'image d'attente HUD (standby) sinon. Appelé à ~25 Hz par GET /video_feed.
        """
        with self._lock:
            if self._is_running and self._latest_jpeg is not None:
                return self._latest_jpeg
            return self._standby_jpeg

    def _run_loop(
        self,
        source: str,
        model: str,
        confidence: float,
        imgsz: int,
        frame_skip: int,
        night_mode: str,
        loop_video: bool,
        enable_attributes: bool = True,
        show_danger_zone: bool = True,
        danger_zone_polygon: Optional[List[tuple]] = None,
    ) -> None:
        """
        Boucle principale d'exécution du pipeline ADAS dans le thread dédié.
        Enchaîne : initialisation/réutilisation des modèles -> lecture vidéo ->
        inférence PRADAS -> filtrage anti-boîtes fantômes -> simulation vitesse/AEB ->
        encodage MJPEG -> diffusion WebSocket.
        """
        try:
            # Étape 1 : Chargement unique des modèles IA (YOLO, TinyCLIP, MiDaS) ou réutilisation du cache.
            # Si l'utilisateur ne change pas de modèle YOLO (même fichier .pt), on évite de recharger
            # les poids en RAM/VRAM et on met simplement à jour les réglages à la volée.
            if (self._pipeline is None or 
                not getattr(self._pipeline, '_models_initialized', False) or 
                getattr(self, '_cached_model', None) != model):
                settings = get_settings()
                settings.detection.yolo_pose_model = model
                settings.detection.confidence_threshold = confidence
                settings.tracking.track_high_thresh = confidence
                settings.tracking.new_track_thresh = confidence
                settings.detection.imgsz = imgsz
                settings.video.frame_skip = max(1, frame_skip)
                settings.night_enhancement.mode = night_mode
                settings.attributes.enabled = enable_attributes
                if danger_zone_polygon is not None and len(danger_zone_polygon) >= 3:
                    settings.danger_zone.polygon_normalized = list(danger_zone_polygon)

                pipeline = PedestrianRiskPipeline(settings=settings)
                pipeline.initialize_models()
                if pipeline._visualizer is not None:
                    pipeline._visualizer.show_danger_zone = show_danger_zone
                self._pipeline = pipeline
                self._cached_model = model
            else:
                # Mise à jour dynamique des seuils sans recréer les modèles déjà chargés
                pipeline = self._pipeline
                pipeline.settings.detection.confidence_threshold = confidence
                pipeline.settings.tracking.track_high_thresh = confidence
                pipeline.settings.tracking.new_track_thresh = confidence
                pipeline.settings.video.frame_skip = max(1, frame_skip)
                pipeline.settings.night_enhancement.mode = night_mode
                pipeline.settings.attributes.enabled = enable_attributes
                if danger_zone_polygon is not None and len(danger_zone_polygon) >= 3:
                    pipeline.set_danger_zone_polygon(danger_zone_polygon)
                if pipeline._visualizer is not None:
                    pipeline._visualizer.show_danger_zone = show_danger_zone
                # Chargement paresseux (lazy) de TinyCLIP s'il était désactivé au premier lancement
                if enable_attributes and getattr(pipeline, '_attribute_classifier', None) is None:
                    from src.attribute_classifier import PedestrianAttributeClassifier
                    pipeline._attribute_classifier = PedestrianAttributeClassifier(pipeline.settings.attributes)
                    pipeline._attribute_classifier.initialize(pipeline._device)

            # Étape 2 : Ouverture du flux vidéo.
            # Si 'source' est uniquement composée de chiffres (ex. '0'), il s'agit d'une webcam.
            # On privilégie CAP_DSHOW sous Windows pour une ouverture rapide et stable, avec repli standard,
            # et on demande le format large 16:9 (1280x720) comme pour les vidéos MP4.
            video_src = int(source) if source.isdigit() else source
            is_webcam = isinstance(video_src, int)
            if is_webcam:
                cap = cv2.VideoCapture(video_src, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    cap = cv2.VideoCapture(video_src)
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            else:
                cap = cv2.VideoCapture(video_src)

            if not cap.isOpened():
                logger.error(f"Cannot open video source: {source}")
                with self._lock:
                    self._is_running = False
                return

            frame_idx = 0
            base_speed = 0.0
            max_urban_speed = 60.0
            prev_gray_small = None

            # Étape 3 : Réinitialisation complète avant de démarrer la lecture.
            # Indispensable pour effacer d'anciens identifiants ByteTrack d'une session précédente.
            pipeline.reset()

            # Étape 4 : Boucle de traitement trame par trame jusqu'à demande d'arrêt ou fin de fichier.
            while not self._stop_event.is_set():
                ret, frame = cap.read()
                if not ret or frame is None:
                    # Sur fichier MP4 en mode boucle, on revient à la trame 0 et on remet à zéro le tracker
                    if loop_video and not source.isdigit():
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        pipeline.reset()
                        frame_idx = 0
                        base_speed = 0.0
                        prev_gray_small = None
                        continue
                    else:
                        logger.info("End of video stream.")
                        break

                frame_idx += 1
                # Si frame_skip > 1, on ne traite qu'une image sur N pour soulager le processeur
                if frame_skip > 1 and (frame_idx % frame_skip) != 0:
                    continue

                # Si la webcam reste en 4:3 (ex. 640x480), recadrage centré en 16:9 pour éviter les bandes noires latérales
                if is_webcam:
                    frame = self._ensure_widescreen_webcam(frame)

                # Étape 5 : Estimation rapide du mouvement visuel de la scène (flux optique simplifié).
                # On compare deux miniatures 160x90 en niveaux de gris pour animer la vitesse simulée
                # uniquement lorsque la caméra ou la scène est réellement en mouvement.
                curr_gray_small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90))
                motion_score = 0.0
                if prev_gray_small is not None:
                    motion_score = float(np.mean(cv2.absdiff(curr_gray_small, prev_gray_small)))
                prev_gray_small = curr_gray_small

                # Étape 6 : Exécution du pipeline complet PRADAS (Nuit -> YOLO -> ByteTrack -> TinyCLIP -> MiDaS/Sténopé -> Risque/TTC).
                # On passe explicitement frame_index=frame_idx pour garantir la synchronisation temporelle.
                annotated, assessments, current_idx = pipeline.process_frame(frame, frame_index=frame_idx)
                fps = pipeline._perf_monitor.fps if hasattr(pipeline, '_perf_monitor') else 0.0
                latency_ms = pipeline._perf_monitor.frame_time_ms if hasattr(pipeline, '_perf_monitor') else 0.0

                # Étape 7 : Filtrage strict anti-boîtes fantômes.
                # On ne garde que les évaluations des piétons dont `last_seen_frame == current_idx`,
                # évitant d'afficher sur le dashboard des tracks déjà sortis du champ de vision.
                seen_track_ids = {
                    p.track_id for p in pipeline._tracker._tracks.values()
                    if p.last_seen_frame == current_idx
                } if pipeline._tracker else set()
                current_assessments = [a for a in assessments if a.track_id in seen_track_ids]

                # Étape 8 : Agrégation du danger global sur la scène (pire niveau de risque et TTC le plus court).
                highest_risk = "NONE"
                threat_ttc = None
                fallback_ttc = None

                for a in current_assessments:
                    level = a.risk_level.value if hasattr(a.risk_level, 'value') else str(a.risk_level)
                    dz_status = (
                        a.danger_zone_status.value
                        if hasattr(a.danger_zone_status, 'value')
                        else str(a.danger_zone_status)
                    )
                    if level == "HIGH":
                        highest_risk = "HIGH"
                    elif level == "MEDIUM" and highest_risk != "HIGH":
                        highest_risk = "MEDIUM"
                    elif level == "LOW" and highest_risk == "NONE":
                        highest_risk = "LOW"

                    if a.ttc_seconds is not None and a.ttc_seconds > 0:
                        if level in ("HIGH", "MEDIUM") or dz_status in ("INSIDE", "APPROACHING"):
                            if threat_ttc is None or a.ttc_seconds < threat_ttc:
                                threat_ttc = a.ttc_seconds
                        elif a.ttc_seconds <= 10.0:
                            if fallback_ttc is None or a.ttc_seconds < fallback_ttc:
                                fallback_ttc = a.ttc_seconds

                lowest_ttc = threat_ttc if threat_ttc is not None else fallback_ttc

                # Étape 9 : Simulation de la dynamique véhicule (vitesse adaptative 0 -> 60 km/h et décision AEB).
                # - Danger critique (HIGH ou TTC < 2.5 s) : freinage d'urgence AEB (-10 km/h par trame).
                # - Danger moyen (MEDIUM) : ralentissement préventif plafonné à 30 km/h.
                # - Voie libre : accélération proportionnelle au mouvement visuel jusqu'à 60 km/h,
                #   ou décélération douce si l'image est immobile (ex. feu rouge / webcam fixe).
                if highest_risk == "HIGH" or (lowest_ttc is not None and lowest_ttc < 2.5):
                    base_speed = max(0.0, base_speed - 10.0)
                elif highest_risk == "MEDIUM":
                    if base_speed > 30.0:
                        base_speed = max(30.0, base_speed - 3.0)
                    elif motion_score >= 2.0:
                        base_speed = min(30.0, base_speed + 1.5)
                else:
                    if motion_score >= 2.0:
                        accel_step = min(4.0, max(1.5, motion_score * 0.25))
                        base_speed = min(max_urban_speed, base_speed + accel_step)
                    else:
                        base_speed = max(0.0, base_speed - 1.5)

                # Étape 10 : Compression JPEG de la trame annotée pour le streaming MJPEG (/video_feed).
                # On normalise la largeur à 1280 px (évite une image webcam réduite ou trop lourde) à qualité JPEG 78.
                if annotated is not None:
                    h, w = annotated.shape[:2]
                    stream_frame = annotated
                    if w > 1280 or (is_webcam and w < 1280):
                        scale = 1280 / w
                        stream_frame = cv2.resize(annotated, (1280, int(round(h * scale))))

                    _, buf = cv2.imencode(".jpg", stream_frame, [cv2.IMWRITE_JPEG_QUALITY, 78])
                    jpeg_bytes = buf.tobytes()

                    # Publication thread-safe des nouvelles valeurs lues par FastAPI
                    with self._lock:
                        self._latest_jpeg = jpeg_bytes
                        self._fps = fps
                        self._frame_index = frame_idx
                        self._total_frames = frame_idx
                        self._highest_risk = highest_risk
                        self._lowest_ttc = lowest_ttc
                        self._simulated_speed_kmh = base_speed

                # Étape 11 : Construction du paquet JSON de télémétrie pour le cockpit WebSocket.
                # Regroupe les compteurs par catégorie (Homme/Femme/Enfant/Inconnu) et la fiche de chaque piéton.
                category_counts = {"HOMME": 0, "FEMME": 0, "ENFANT": 0, "INCONNU": 0}
                pedestrians_payload = []
                for a in current_assessments:
                    cat = getattr(a, "pedestrian_category", "INCONNU")
                    if cat not in category_counts:
                        cat = "INCONNU"
                    category_counts[cat] += 1
                    pedestrians_payload.append({
                        "track_id": int(a.track_id),
                        "distance_m": round(float(a.distance_meters), 1) if a.distance_meters is not None else None,
                        "ttc_s": round(float(a.ttc_seconds), 1) if a.ttc_seconds is not None else None,
                        "risk_level": a.risk_level.value if hasattr(a.risk_level, 'value') else str(a.risk_level),
                        "risk_score": round(float(a.risk_score), 2),
                        "intent": a.intent_state.value if hasattr(a.intent_state, 'value') else str(a.intent_state),
                        "danger_zone": a.danger_zone_status.value if hasattr(a.danger_zone_status, 'value') else str(a.danger_zone_status),
                        "category": cat,
                        "category_confidence": round(float(getattr(a, "category_confidence", 0.0)), 2),
                        "expected_height_m": round(float(getattr(a, "expected_height_m", 1.70)), 2),
                    })

                telemetry = {
                    "event_type": "telemetry_update",
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "frame_index": frame_idx,
                    "fps": round(fps, 1),
                    "latency_ms": round(latency_ms, 0),
                    "speed_kmh": round(base_speed, 1),
                    "active_pedestrians_count": len(current_assessments),
                    "category_counts": category_counts,
                    "highest_risk": highest_risk,
                    "lowest_ttc": round(lowest_ttc, 2) if lowest_ttc is not None else None,
                    "collision_warning": highest_risk == "HIGH" or (lowest_ttc is not None and lowest_ttc < 2.5),
                    "pedestrians": pedestrians_payload,
                }

                # Étape 12 : Envoi inter-thread asynchrone vers tous les clients WebSocket connectés.
                # `run_coroutine_threadsafe` planifie `broadcast()` dans la boucle asyncio de FastAPI
                # sans ralentir ni bloquer le thread vidéo.
                if self._ws_manager and self._asyncio_loop and self._ws_manager.has_clients:
                    asyncio.run_coroutine_threadsafe(
                        self._ws_manager.broadcast(telemetry),
                        self._asyncio_loop
                    )

            # Fermeture du flux OpenCV et libération des ressources du pipeline
            cap.release()
            pipeline.cleanup()

        except Exception as e:
            logger.error(f"Error in pipeline service thread: {e}", exc_info=True)
        finally:
            # Garantit que le statut repasse à l'arrêt même en cas d'exception imprévue
            with self._lock:
                self._is_running = False
                self._highest_risk = "NONE"
                self._lowest_ttc = None

    @staticmethod
    def _ensure_widescreen_webcam(frame: np.ndarray) -> np.ndarray:
        """Recadre verticalement au centre en 16:9 si la webcam délivre du 4:3 (sans étirement)."""
        if frame is None or frame.size == 0:
            return frame
        h, w = frame.shape[:2]
        if h > 0 and (w / float(h)) < 1.65:
            target_h = int(round(w * 9.0 / 16.0))
            if 0 < target_h < h:
                y0 = (h - target_h) // 2
                return frame[y0:y0 + target_h, :]
        return frame

    def _create_standby_frame(self) -> bytes:
        """
        Génère avec OpenCV une image statique 1280x720 au format JPEG servant d'écran
        d'attente sobre et lisible pour inviter l'utilisateur à choisir une entrée.
        """
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        img[:] = (22, 16, 11)  # Fond bleu nuit profond (#0B1016 en BGR)

        # Grille discrète d'arrière-plan
        for y in range(0, 720, 60):
            cv2.line(img, (0, y), (1280, y), (34, 24, 17), 1)
        for x in range(0, 1280, 80):
            cv2.line(img, (x, 0), (x, 720), (34, 24, 17), 1)

        # Carte centrale sobre avec bordure cyan (BGR: bleu=255, vert=210, rouge=0)
        card_x1, card_y1, card_x2, card_y2 = 280, 185, 1000, 535
        cv2.rectangle(img, (card_x1, card_y1), (card_x2, card_y2), (38, 25, 16), -1)
        cv2.rectangle(img, (card_x1, card_y1), (card_x2, card_y2), (245, 200, 20), 2)

        def draw_centered(text: str, cy: int, font, scale: float, color, thickness: int) -> None:
            (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
            cv2.putText(img, text, ((1280 - tw) // 2, cy + th // 2), font, scale, color, thickness, cv2.LINE_AA)

        draw_centered("PRADAS", 245, cv2.FONT_HERSHEY_DUPLEX, 1.15, (255, 255, 255), 2)
        draw_centered("Choisissez une entree ci-dessous pour commencer", 308, cv2.FONT_HERSHEY_SIMPLEX, 0.72, (245, 210, 40), 2)

        # Deux badges organises : Webcam ou Video MP4
        pill_y1, pill_y2 = 365, 425
        pills = [
            (345, 615, "Webcam (Temps reel)"),
            (665, 935, "Video MP4 / MOT17"),
        ]
        for px1, px2, label in pills:
            cv2.rectangle(img, (px1, pill_y1), (px2, pill_y2), (55, 38, 25), -1)
            cv2.rectangle(img, (px1, pill_y1), (px2, pill_y2), (210, 165, 40), 1)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.60, 2)
            tx = px1 + (px2 - px1 - tw) // 2
            ty = pill_y1 + (pill_y2 - pill_y1 + th) // 2
            cv2.putText(img, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (245, 245, 245), 2, cv2.LINE_AA)

        draw_centered("Selectionnez Source puis cliquez sur  'Demarrer ADAS'", 485, cv2.FONT_HERSHEY_SIMPLEX, 0.58, (195, 180, 165), 1)

        _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return buf.tobytes()


# Instance singleton unique importée par api/server.py pour piloter tout le backend vidéo
pipeline_service = PipelineService()

