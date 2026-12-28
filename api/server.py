"""
PRADAS — Serveur FastAPI et Backend du Cockpit Numérique Automobile (server.py).

Rôle global :
    Ce fichier constitue la couche réseau (Web & API) de PRADAS. Il fait le pont
    entre le moteur de vision par ordinateur (exécuté en arrière-plan dans un
    thread séparé via `pipeline_service`) et l'interface graphique du cockpit
    affichée dans le navigateur.

Architecture des communications :
    1. HTTP GET  /                -> Sert l'interface HTML/JS du tableau de bord.
    2. HTTP GET  /video_feed      -> Diffuse la vidéo annotée en streaming MJPEG.
    3. HTTP REST /api/...         -> Pilote le démarrage, l'arrêt et les réglages.
    4. WebSocket /ws/alerts       -> Pousse en temps réel la télémétrie et les alertes FCW/AEB.
    5. HTTP GET  /status, /health -> Endpoints de supervision et de tests automatisés.
"""

import asyncio
import os
import time
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from api.schemas import StatusResponse, HealthResponse, RiskEventSchema
from api.websocket_manager import WebSocketManager
from api.pipeline_service import pipeline_service
from utils.logging_config import get_logger

logger = get_logger("api_server")

# État global partagé en mémoire : sert à exposer rapidement la disponibilité
# des modèles, l'état du pipeline et le nombre de trames traitées sur /status et /health.
_app_state = {
    "models_initialized": False,
    "pipeline_status": "idle",
    "last_timestamp": None,
    "device": "cpu",
    "total_frames": 0,
}

# Gestionnaire central des connexions WebSocket.
# max_queue_size=100 borne la mémoire par client : si un navigateur est trop lent,
# les anciens messages sont écartés pour ne jamais bloquer l'inférence vidéo.
ws_manager = WebSocketManager(max_queue_size=100)


class PipelineStartRequest(BaseModel):
    """
    Modèle de validation Pydantic pour la requête POST /api/pipeline/start.
    Garantit que les paramètres envoyés par le cockpit respectent des bornes sûres
    avant d'être transmis au moteur IA.
    """
    # Source vidéo : '0' pour la webcam principale, ou chemin relatif vers un fichier MP4
    source: str = Field(default="0", description="Camera index (e.g. '0') or video file path")
    # Chemin des poids YOLO entraînés (v3 YOLO26s par défaut pour 91.95% mAP@0.5)
    model: str = Field(default="models/best_v3.pt", description="Path to trained YOLO weights")
    # Seuil minimal de confiance pour retenir une détection piéton (borné entre 0.05 et 0.95)
    confidence: float = Field(default=0.25, ge=0.05, le=0.95)
    # Résolution d'inférence YOLO (ex. 960 ou 1280 px pour mieux voir les piétons lointains)
    imgsz: int = Field(default=960, ge=320, le=1920)
    # Pas d'échantillonnage : 1 = traiter chaque image, 2 = 1 image sur 2 (allège le CPU)
    frame_skip: int = Field(default=1, ge=1, le=10)
    # Mode de vision nocturne : 'auto' (active Gamma+CLAHE si luminance < 80), 'on' ou 'off'
    night_mode: str = Field(default="auto")
    # Active la lecture en boucle infinie lorsqu'une vidéo MP4 arrive à sa fin
    loop_video: bool = Field(default=True)
    # Active ou désactive la cascade TinyCLIP (classification Homme / Femme / Enfant)
    enable_attributes: bool = Field(default=True, description="Enable Stage-2 Homme/Femme/Enfant classifier")
    # Affiche ou masque le trapèze représentant le couloir de danger devant le véhicule
    show_danger_zone: bool = Field(default=True, description="Display trapezoidal ADAS danger zone overlay")
    # Sommets normalisés [0..1] personnalisés pour la zone de danger de la vidéo sélectionnée
    danger_zone_polygon: Optional[List[List[float]]] = Field(
        default=None,
        description="Optional normalized danger zone vertices [[x, y], ...]"
    )


class DangerZoneUpdateRequest(BaseModel):
    """Requête de mise à jour en direct (ou sauvegarde par source) du polygone de zone de danger."""
    source: Optional[str] = Field(default=None, description="Video source identifier (e.g. '0' or 'data/input/ouislane.mp4')")
    polygon_normalized: Optional[List[List[float]]] = Field(
        default=None,
        description="Normalized vertices [[x, y], ...] in [0, 1]"
    )
    show_danger_zone: Optional[bool] = Field(default=None, description="Show/hide overlay live")


class DangerZoneResetRequest(BaseModel):
    """Requête de réinitialisation de la zone de danger pour une vidéo donnée."""
    source: str = Field(default="0", description="Video source identifier")


def create_app() -> FastAPI:
    """
    Fabrique (factory) de l'application FastAPI.
    Configure le serveur web, les middlewares, les événements de cycle de vie
    ainsi que l'ensemble des routes HTTP et WebSocket.
    """
    # Étape 1 : Instanciation du serveur FastAPI (génère aussi la doc Swagger sur /docs)
    app = FastAPI(
        title="PRADAS API & Cockpit",
        description="Pedestrian Risk-Aware Driver Assistance System — Automotive Digital Cockpit",
        version="2.0.0",
    )

    # Étape 2 : Activation du CORS pour autoriser des clients externes (ex. app mobile Flutter
    # ou frontend séparé) à interroger l'API sans blocage navigateur.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Étape 3 : Événement exécuté au démarrage du serveur Uvicorn.
    # On injecte la boucle événementielle asyncio active et le WebSocketManager dans
    # pipeline_service afin que le thread d'inférence puisse pousser des alertes JSON.
    @app.on_event("startup")
    async def startup_event() -> None:
        """Relie la boucle asyncio de FastAPI au service d'inférence en arrière-plan."""
        loop = asyncio.get_running_loop()
        pipeline_service.set_asyncio_loop(loop)
        pipeline_service.set_ws_manager(ws_manager)
        logger.info("PRADAS API & Cockpit initialized.")

    # Étape 4 : Événement exécuté à l'extinction du serveur (Ctrl+C ou arrêt du processus).
    # Garantit l'arrêt propre du thread vidéo et la libération immédiate de la webcam.
    @app.on_event("shutdown")
    async def shutdown_event() -> None:
        """Stoppe le thread vidéo et libère les ressources matérielles à la fermeture."""
        pipeline_service.stop()

    # ─── 1. Interface Web du Cockpit ──────────────────────────────────────────
    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon():
        """Répond 204 (vide) aux navigateurs demandant un favicon, évitant du bruit 404 dans les logs."""
        return HTMLResponse(content="", status_code=204)

    @app.get("/", response_class=HTMLResponse)
    async def get_dashboard() -> HTMLResponse:
        """
        Lit et renvoie le template HTML du cockpit automobile (api/templates/dashboard.html).
        Retourne une erreur 404 explicite si le fichier template est manquant.
        """
        html_path = Path(__file__).resolve().parent / "templates" / "dashboard.html"
        if html_path.exists():
            return HTMLResponse(content=html_path.read_text(encoding="utf-8"))
        return HTMLResponse(content="<h1>PRADAS Cockpit: template not found</h1>", status_code=404)

    # ─── 2. Diffusion du flux vidéo annoté (MJPEG) ────────────────────────────
    @app.get("/video_feed")
    async def video_feed() -> StreamingResponse:
        """
        Diffuse en continu les trames JPEG générées par le pipeline sous forme de flux MJPEG.
        Technique utilisée : protocole HTTP multipart (`multipart/x-mixed-replace`) où chaque
        image remplace la précédente dans la balise <img> du cockpit sans recharger la page.
        """
        async def frame_stream():
            while True:
                # Récupère la dernière image disponible (ou l'écran standby si le pipeline est à l'arrêt)
                frame_bytes = pipeline_service.get_latest_frame_bytes()
                # Formate la trame selon la norme MJPEG avec son délimiteur '--frame'
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                )
                # Cadence l'envoi à ~25 images/seconde (40 ms) pour ne pas saturer le navigateur
                await asyncio.sleep(0.04)

        return StreamingResponse(
            frame_stream(),
            media_type="multipart/x-mixed-replace; boundary=frame"
        )

    # ─── 3. Endpoints REST de gestion des sources, des modèles et du pipeline ─
    @app.get("/api/sources")
    async def get_sources():
        """Renvoie la liste des sources vidéo détectées (Webcam index 0 + vidéos MP4 dans data/input)."""
        return pipeline_service.list_sources()

    @app.get("/api/models")
    async def get_models():
        """Renvoie la liste des poids YOLO disponibles dans models/ (v3, v2, v1 ou fallback COCO)."""
        return pipeline_service.list_models()

    @app.post("/api/pipeline/start")
    async def start_pipeline(req: PipelineStartRequest):
        """
        Démarre l'analyse temps réel avec la configuration choisie dans le cockpit.
        Ne bloque pas la requête HTTP : le traitement vidéo s'exécute dans un thread séparé.
        """
        # Étape 1 : Rattache la boucle asyncio courante au service (utile lors des tests ou redémarrages)
        try:
            loop = asyncio.get_running_loop()
            pipeline_service.set_asyncio_loop(loop)
        except RuntimeError:
            pass
        pipeline_service.set_ws_manager(ws_manager)

        # Étape 2 : Déclenche le thread d'inférence avec les paramètres validés par Pydantic
        started = pipeline_service.start(
            source=req.source,
            model=req.model,
            confidence=req.confidence,
            imgsz=req.imgsz,
            frame_skip=req.frame_skip,
            night_mode=req.night_mode,
            loop_video=req.loop_video,
            enable_attributes=req.enable_attributes,
            show_danger_zone=req.show_danger_zone,
            danger_zone_polygon=req.danger_zone_polygon,
        )
        # Étape 3 : Met à jour l'état partagé si le pipeline a démarré avec succès
        if started:
            update_app_state(models_initialized=True, pipeline_status="running")
        return {"success": started, "status": pipeline_service.get_status()}

    @app.post("/api/pipeline/stop")
    async def stop_pipeline():
        """Demande l'arrêt du thread vidéo, réinitialise le tracker et repasse l'état à 'idle'."""
        stopped = pipeline_service.stop()
        update_app_state(pipeline_status="idle")
        return {"success": stopped, "status": pipeline_service.get_status()}

    @app.get("/api/pipeline/status")
    async def get_pipeline_status():
        """Retourne un instantané des métriques courantes (running, FPS, TTC minimal, risque, vitesse)."""
        return pipeline_service.get_status()

    @app.get("/api/danger_zones")
    async def get_danger_zones():
        """Retourne la zone de danger par défaut et les zones personnalisées enregistrées par vidéo."""
        return pipeline_service.get_danger_zones()

    @app.post("/api/pipeline/danger_zone")
    async def update_danger_zone(req: DangerZoneUpdateRequest):
        """Met à jour la zone de danger en direct et la mémorise pour la vidéo sélectionnée."""
        if req.polygon_normalized is not None:
            if len(req.polygon_normalized) < 3 or any(len(pt) != 2 for pt in req.polygon_normalized):
                return JSONResponse(
                    status_code=422,
                    content={"detail": "polygon_normalized must contain at least 3 [x, y] points."},
                )
        return pipeline_service.update_danger_zone(
            polygon_normalized=req.polygon_normalized,
            show_danger_zone=req.show_danger_zone,
            source=req.source,
        )

    @app.post("/api/pipeline/danger_zone/reset")
    async def reset_danger_zone(req: DangerZoneResetRequest):
        """Réinitialise la zone de danger d'une source vidéo aux coordonnées par défaut."""
        return pipeline_service.reset_danger_zone(req.source)

    # ─── 4. Endpoints de santé et de statut (utilisés pour la supervision/tests)
    @app.get("/status", response_model=StatusResponse)
    async def get_status() -> StatusResponse:
        """
        Endpoint structuré (schéma StatusResponse) exposant l'état de l'API,
        le nombre de clients WebSocket connectés et le total de trames traitées.
        """
        svc_status = pipeline_service.get_status()
        is_running = svc_status["running"]
        return StatusResponse(
            status="running",
            api_version="1.0.0",
            models_initialized=_app_state["models_initialized"] or is_running,
            active_ws_clients=ws_manager.client_count,
            pipeline_status="running" if is_running else _app_state["pipeline_status"],
            last_processing_timestamp=_app_state["last_timestamp"],
            device=_app_state["device"],
            total_frames_processed=svc_status["total_frames"] if is_running else _app_state["total_frames"],
        )

    @app.get("/health", response_model=HealthResponse)
    async def get_health() -> HealthResponse:
        """Endpoint léger de vérification de santé (health check) indiquant si l'API répond."""
        svc_status = pipeline_service.get_status()
        is_running = svc_status["running"]
        return HealthResponse(
            healthy=True,
            api_up=True,
            models_ready=_app_state["models_initialized"] or is_running,
            pipeline_running=is_running or (_app_state["pipeline_status"] == "running"),
        )

    # ─── 5. WebSocket de télémétrie et alertes temps réel ─────────────────────
    @app.websocket("/ws/alerts")
    async def websocket_alerts(websocket: WebSocket) -> None:
        """
        Canal WebSocket bidirectionnel dédié à la télémétrie temps réel.
        Le serveur pousse automatiquement les paquets JSON à chaque trame traitée ;
        cette boucle écoute aussi d'éventuels messages clients (ex. 'ping' -> 'pong')
        et détecte la fermeture de l'onglet pour nettoyer la liste des clients.
        """
        # Étape 1 : S'assure que le service connaît la boucle asyncio active avant d'accepter le client
        loop = asyncio.get_running_loop()
        pipeline_service.set_asyncio_loop(loop)
        pipeline_service.set_ws_manager(ws_manager)

        # Étape 2 : Accepte la connexion et attribue un identifiant unique (client_1, client_2...)
        client_id = await ws_manager.connect(websocket)
        try:
            # Étape 3 : Maintient le canal ouvert et répond au mécanisme heartbeat 'ping' / 'pong'
            while True:
                data = await websocket.receive_text()
                if data.strip().lower() == "ping":
                    await websocket.send_text("pong")
        except WebSocketDisconnect:
            # Fermeture volontaire par le client (changement de page, fermeture du navigateur)
            await ws_manager.disconnect(client_id)
        except Exception as e:
            # Fermeture brutale ou erreur réseau : on désinscrit proprement le client
            logger.warning(f"WebSocket error for {client_id}: {e}")
            await ws_manager.disconnect(client_id)

    return app


def update_app_state(
    models_initialized: bool = None,
    pipeline_status: str = None,
    device: str = None,
    total_frames: int = None
) -> None:
    """
    Met à jour de façon sélective le dictionnaire global `_app_state`
    et actualise l'horodatage UTC de la dernière opération.
    """
    if models_initialized is not None:
        _app_state["models_initialized"] = models_initialized
    if pipeline_status is not None:
        _app_state["pipeline_status"] = pipeline_status
    if device is not None:
        _app_state["device"] = device
    if total_frames is not None:
        _app_state["total_frames"] = total_frames
    _app_state["last_timestamp"] = time.strftime(
        "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
    )
