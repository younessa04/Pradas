"""
PRADAS — Moteur d'Évaluation du Risque et Time-To-Collision (risk_ttc_engine.py).

Rôle : Module central de décision combinant 5 signaux (position dans la zone de
danger, TTC, tendance de profondeur MiDaS, intention et confiance) en un score
de risque global [0, 1] et un niveau discret (LOW / MEDIUM / HIGH).
Intègre la surcharge de sécurité par proximité immédiate (< 2 m), la priorité
enfant Euro NCAP (alerte anticipée à TTC < 3,5 s et bonus +0,15), l'hystérésis
temporelle anti-clignotement et le temps de refroidissement (cooldown) des alertes.

Limite : Prototype académique de recherche (non certifié ADAS véhicule de série).
"""

import time
import math
import numpy as np
from enum import Enum
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from config.settings import RiskConfig, DangerZoneConfig
from src.tracker import TrackedPedestrian
from src.intent_analyzer import IntentState, IntentResult
from utils.logging_config import get_logger

logger = get_logger("risk_engine")


class RiskLevel(str, Enum):
    """Pedestrian risk classification."""
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class DangerZoneStatus(str, Enum):
    """Pedestrian position relative to danger zone."""
    OUTSIDE = "OUTSIDE"
    APPROACHING = "APPROACHING"
    INSIDE = "INSIDE"
    LEAVING = "LEAVING"
    UNKNOWN = "UNKNOWN"


class TTCMethod(str, Enum):
    """Method used to estimate TTC."""
    BBOX_EXPANSION = "bbox_expansion"
    DEPTH_TREND = "depth_trend"
    CALIBRATED_METRIC = "calibrated_metric"
    UNAVAILABLE = "unavailable"


@dataclass
class RiskAssessment:
    """
    Complete risk assessment for a single pedestrian.

    All fields are JSON-serializable via to_dict().
    """
    track_id: int
    risk_level: RiskLevel = RiskLevel.LOW
    risk_score: float = 0.0

    # TTC
    ttc_seconds: Optional[float] = None
    ttc_method: TTCMethod = TTCMethod.UNAVAILABLE
    ttc_confidence: float = 0.0

    # Depth
    relative_depth: Optional[float] = None
    distance_meters: Optional[float] = None  # Only if calibrated

    # Intent
    intent_state: IntentState = IntentState.UNKNOWN
    danger_zone_status: DangerZoneStatus = DangerZoneStatus.UNKNOWN

    # Explanations
    reason_codes: List[str] = field(default_factory=list)

    # Semantic attribute classification (Stage 2)
    pedestrian_category: str = "INCONNU"
    category_confidence: float = 0.0
    expected_height_m: float = 1.70

    # Metadata
    timestamp: str = ""
    frame_index: int = 0

    # Convertit l'évaluation de risque complète en dictionnaire JSON (API/WebSocket).
    def to_dict(self) -> dict:
        """Convert to JSON-serializable dictionary."""
        return {
            "track_id": self.track_id,
            "risk_level": self.risk_level.value,
            "risk_score": round(self.risk_score, 3),
            "ttc_seconds": round(self.ttc_seconds, 2) if self.ttc_seconds is not None else None,
            "ttc_method": self.ttc_method.value,
            "ttc_confidence": round(self.ttc_confidence, 3),
            "relative_depth": round(self.relative_depth, 3) if self.relative_depth is not None else None,
            "distance_meters": round(self.distance_meters, 2) if self.distance_meters is not None else None,
            "intent_state": self.intent_state.value,
            "danger_zone_status": self.danger_zone_status.value,
            "pedestrian_category": self.pedestrian_category,
            "category_confidence": round(self.category_confidence, 3),
            "expected_height_m": round(self.expected_height_m, 2),
            "reason_codes": self.reason_codes,
            "timestamp": self.timestamp,
            "frame_index": self.frame_index,
        }


class PedestrianRiskEngine:
    """
    Risk assessment engine combining multiple evidence sources.

    Uses a configurable weighted scoring model with temporal smoothing,
    hysteresis, and alert cooldowns to produce stable risk assessments.
    """

    # Initialise les seuils de risque, poids de scoring et historiques d'hystérésis.
    def __init__(
        self,
        risk_config: Optional[RiskConfig] = None,
        danger_zone_config: Optional[DangerZoneConfig] = None
    ):
        """
        Args:
            risk_config: Risk thresholds and weights.
            danger_zone_config: Danger zone configuration.
        """
        self.config = risk_config or RiskConfig()
        self.dz_config = danger_zone_config or DangerZoneConfig()

        # Per-track risk history for smoothing and hysteresis
        self._risk_history: Dict[int, deque] = {}
        self._last_alert_time: Dict[int, float] = {}
        self._previous_risk: Dict[int, RiskLevel] = {}

        logger.info(f"RiskEngine initialized: "
                    f"high_threshold={self.config.high_risk_threshold}, "
                    f"medium_threshold={self.config.medium_risk_threshold}")

    # Évalue le risque pour tous les piétons suivis et supprime l'historique des pistes expirées.
    def assess(
        self,
        tracked_pedestrians: List[TrackedPedestrian],
        intent_results: Dict[int, IntentResult],
        depth_values: Dict[int, Optional[float]],
        metric_distances: Dict[int, Optional[float]],
        frame_index: int,
        timestamp: Optional[str] = None,
        attributes: Optional[Dict[int, Any]] = None
    ) -> List[RiskAssessment]:
        """
        Assess risk for all tracked pedestrians.

        Args:
            tracked_pedestrians: Currently tracked pedestrians.
            intent_results: Intent analysis results per track.
            depth_values: Relative depth per track.
            metric_distances: Calibrated metric distances per track (may be None).
            frame_index: Current frame index.
            timestamp: ISO-format timestamp string.
            attributes: Optional Stage-2 pedestrian attribute results per track.

        Returns:
            List of RiskAssessment objects.
        """
        ts = timestamp or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        assessments: List[RiskAssessment] = []

        for ped in tracked_pedestrians:
            tid = ped.track_id
            intent = intent_results.get(tid, IntentResult(track_id=tid))
            rel_depth = depth_values.get(tid)
            metric_dist = metric_distances.get(tid)
            attr = attributes.get(tid) if attributes else None

            assessment = self._assess_single(
                ped, intent, rel_depth, metric_dist, frame_index, ts, attr=attr
            )
            assessments.append(assessment)

        # Clean up history for expired tracks
        active_ids = {p.track_id for p in tracked_pedestrians}
        expired = [tid for tid in self._risk_history if tid not in active_ids]
        for tid in expired:
            del self._risk_history[tid]
            self._previous_risk.pop(tid, None)
            self._last_alert_time.pop(tid, None)

        return assessments

    # Calcule le score de risque final (5 signaux, proximité, priorité Enfant, hystérésis).
    def _assess_single(
        self,
        ped: TrackedPedestrian,
        intent: IntentResult,
        relative_depth: Optional[float],
        metric_distance: Optional[float],
        frame_index: int,
        timestamp: str,
        attr: Optional[Any] = None
    ) -> RiskAssessment:
        """Assess risk for a single pedestrian."""
        tid = ped.track_id
        reasons: List[str] = []

        # Étape 1 : Récupère la catégorie sémantique (Homme/Femme/Enfant) et sa hauteur nominale
        if attr is not None:
            raw_cat = getattr(attr, "category", "INCONNU")
            ped_category = raw_cat.value if hasattr(raw_cat, "value") else str(raw_cat)
            cat_conf = float(getattr(attr, "confidence", 0.0))
            exp_height = float(getattr(attr, "estimated_height_m", 1.70))
        else:
            ped_category = getattr(ped, "category", "INCONNU")
            cat_conf = float(getattr(ped, "category_confidence", 0.0))
            exp_height = float(getattr(ped, "expected_height_m", 1.70))

        # Initialise la fiche d'évaluation de risque
        assessment = RiskAssessment(
            track_id=tid,
            relative_depth=relative_depth,
            distance_meters=metric_distance,
            intent_state=intent.state,
            pedestrian_category=ped_category,
            category_confidence=cat_conf,
            expected_height_m=exp_height,
            timestamp=timestamp,
            frame_index=frame_index,
        )

        # Étape 2 : Score de position par rapport à la zone de danger
        dz_score = 0.0
        if intent.in_danger_zone:
            assessment.danger_zone_status = DangerZoneStatus.INSIDE
            dz_score = 1.0
            reasons.append("INSIDE_DANGER_ZONE")
        elif intent.approaching_danger_zone:
            assessment.danger_zone_status = DangerZoneStatus.APPROACHING
            dz_score = 0.6
            reasons.append("APPROACHING_DANGER_ZONE")
        else:
            assessment.danger_zone_status = DangerZoneStatus.OUTSIDE
            dz_score = 0.0

        # Étape 3 : Estimation et score du Time-To-Collision (TTC)
        ttc_score = 0.0
        ttc_val, ttc_method, ttc_conf = self._estimate_ttc(
            ped, relative_depth, metric_distance, in_danger_zone=intent.in_danger_zone
        )
        assessment.ttc_seconds = ttc_val
        assessment.ttc_method = ttc_method
        assessment.ttc_confidence = ttc_conf

        if ttc_val is not None and ttc_conf > 0.3:
            if ttc_val < self.config.ttc_critical:
                ttc_score = 1.0
                reasons.append("CRITICAL_TTC")
            elif ped_category == "ENFANT" and ttc_val < 3.5:
                # Seuil anticipé Euro NCAP pour les enfants (< 3,5 s au lieu de < 2,5 s)
                ttc_score = max(ttc_score, 0.85)
                reasons.append("CHILD_CRITICAL_TTC")
            elif ttc_val < self.config.ttc_warning:
                ttc_score = 0.6
                reasons.append("SHORT_TTC")
            else:
                ttc_score = 0.2

        # Étape 4 : Score de tendance de profondeur MiDaS (positif = rapprochement)
        depth_score = 0.0
        if relative_depth is not None and len(ped.history.depths) >= 3:
            depths = list(ped.history.depths)
            trend = (depths[-1] - depths[-3]) / 3.0
            if trend > 0.02:
                depth_score = min(1.0, trend * 10)
                reasons.append("APPROACHING_DEPTH_TREND")
            elif trend < -0.02:
                depth_score = 0.0
                reasons.append("RECEDING_DEPTH_TREND")

        # Étape 5 : Score d'intention de traversée
        intent_score = 0.0
        if intent.state == IntentState.POSSIBLE_CROSSING:
            intent_score = 0.9
            reasons.append("POSSIBLE_CROSSING_INTENT")
        elif intent.state == IntentState.ENTERING_DANGER_ZONE:
            intent_score = 0.7
            reasons.append("ENTERING_VEHICLE_PATH")
        elif intent.state == IntentState.MOVING:
            intent_score = 0.3
        elif intent.state == IntentState.STATIONARY:
            intent_score = 0.1
        elif intent.state == IntentState.UNKNOWN:
            # Par prudence, des données manquantes ne sont jamais classées risque nul
            intent_score = 0.4
            reasons.append("INSUFFICIENT_INTENT_DATA")

        # Étape 6 : Fusion pondérée des 5 signaux en un score global [0, 1]
        conf_score = min(1.0, ped.confidence)

        risk_score = (
            self.config.weight_danger_zone * dz_score +
            self.config.weight_ttc * ttc_score +
            self.config.weight_depth_trend * depth_score +
            self.config.weight_intent * intent_score +
            self.config.weight_confidence * conf_score
        )

        # Étape 7 : Surcharge de sécurité par proximité immédiate (même si le piéton est immobile)
        if metric_distance is not None:
            if metric_distance < 2.0:
                dz_score = max(dz_score, 1.0)
                risk_score = max(risk_score, 0.85)
                reasons.append("CRITICAL_PROXIMITY (<2m)")
            elif metric_distance < 3.5:
                dz_score = max(dz_score, 0.8)
                risk_score = max(risk_score, 0.65)
                reasons.append("HIGH_PROXIMITY (<3.5m)")
            elif metric_distance < 6.0:
                dz_score = max(dz_score, 0.5)
                risk_score = max(risk_score, 0.45)
                reasons.append("MEDIUM_PROXIMITY (<6m)")
        elif relative_depth is not None and relative_depth > 0.60:
            dz_score = max(dz_score, 0.8)
            risk_score = max(risk_score, 0.70)
            reasons.append("HIGH_DEPTH_PROXIMITY")
        elif ped.height > 260:
            dz_score = max(dz_score, 0.75)
            risk_score = max(risk_score, 0.65)
            reasons.append("LARGE_BBOX_PROXIMITY")

        # Étape 8 : Priorité Enfant Euro NCAP (+0.15 sur le score si enfant proche ou en zone)
        if ped_category == "ENFANT" and (
            intent.in_danger_zone
            or intent.approaching_danger_zone
            or (metric_distance is not None and metric_distance < 8.0)
        ):
            risk_score += 0.15
            reasons.append("VULNERABLE_CHILD_PRIORITY")

        # Borne le score final entre 0 et 1
        risk_score = max(0.0, min(1.0, risk_score))
        assessment.risk_score = risk_score
        assessment.reason_codes = reasons

        # Étape 9 : Conversion du score en niveau discret (HIGH / MEDIUM / LOW)
        if risk_score >= self.config.high_risk_threshold:
            assessment.risk_level = RiskLevel.HIGH
        elif risk_score >= self.config.medium_risk_threshold:
            assessment.risk_level = RiskLevel.MEDIUM
        else:
            assessment.risk_level = RiskLevel.LOW

        # Étape 10 : Hystérésis temporelle (évite les alertes qui clignotent d'une frame à l'autre)
        assessment = self._apply_hysteresis(tid, assessment, frame_index)

        return assessment

    # Estime le Time-To-Collision en essayant les méthodes par ordre de fiabilité.
    def _estimate_ttc(
        self,
        ped: TrackedPedestrian,
        relative_depth: Optional[float],
        metric_distance: Optional[float],
        in_danger_zone: bool = False,
    ) -> Tuple[Optional[float], TTCMethod, float]:
        """
        Estimate Time-to-Collision using available methods.

        Returns:
            (ttc_seconds, method, confidence)
            ttc_seconds is None if TTC cannot be reliably estimated.
        """
        best: Tuple[Optional[float], TTCMethod, float] = (None, TTCMethod.UNAVAILABLE, 0.0)

        # Priorité 1 : Méthode C — TTC métrique calibré (si disponible)
        metric_ttc = self._ttc_calibrated_metric(ped, metric_distance)
        if metric_ttc is not None:
            best = metric_ttc
        else:
            # Priorité 2 : Méthode A — TTC par vitesse d'agrandissement de la boîte englobante
            bbox_ttc = self._ttc_bbox_expansion(ped)
            if bbox_ttc is not None:
                best = bbox_ttc
            else:
                # Priorité 3 : Méthode B — TTC approximatif via tendance de profondeur MiDaS
                depth_ttc = self._ttc_depth_trend(ped, relative_depth)
                if depth_ttc is not None:
                    best = depth_ttc

        # Repli de sécurité ADAS : si le piéton est DANS la zone de danger ou très proche (< 2.5 m),
        # on ne doit jamais afficher TTC=None/SAFE même s'il ne grossit plus en pixels (immobile/traversée).
        # Estimation prudente avec vitesse d'approche urbaine nominale v_ref = 3.5 m/s (~12.6 km/h).
        if metric_distance is not None and metric_distance > 0 and (in_danger_zone or metric_distance < 2.5):
            prox_ttc = max(0.2, min(10.0, float(metric_distance) / 3.5))
            if best[0] is None or prox_ttc < best[0]:
                return (prox_ttc, TTCMethod.BBOX_EXPANSION, 0.55)

        return best

    # Méthode C (prioritaire) : TTC via distance métrique calibrée et vitesse d'approche.
    def _ttc_calibrated_metric(
        self,
        ped: TrackedPedestrian,
        metric_distance: Optional[float]
    ) -> Optional[Tuple[Optional[float], TTCMethod, float]]:
        """
        Method C: TTC from calibrated metric distance and closing speed.

        Only used when metric distance is available and closing speed
        can be estimated from temporal distance observations.
        """
        if metric_distance is None:
            return None

        # Need multiple metric distance observations
        # For now, we only have relative depth history, not metric history
        # This method is activated when set_calibration is used on depth estimator
        # and the system has accumulated enough metric observations

        return None  # Not yet available without metric history

    # Méthode A : TTC approximatif via la vitesse d'agrandissement de la boîte.
    def _ttc_bbox_expansion(
        self,
        ped: TrackedPedestrian
    ) -> Optional[Tuple[Optional[float], TTCMethod, float]]:
        """
        Method A: TTC from bounding-box height expansion rate.

        LIMITATION: This is an IMAGE-PLANE approximation only.
        It should NOT be presented as calibrated physical TTC.
        Under a pinhole model, bbox height growth inversely relates
        to distance change, but accuracy depends on many assumptions.
        """
        heights = list(ped.history.bbox_heights)
        timestamps = list(ped.history.timestamps)

        if len(heights) < self.config.ttc_min_observations:
            return None
        if len(timestamps) < len(heights):
            return None

        # Use recent observations
        n = min(10, len(heights))
        recent_h = heights[-n:]
        recent_t = timestamps[-n:]

        dt = recent_t[-1] - recent_t[0]
        if dt < 0.1:
            return None

        dh = recent_h[-1] - recent_h[0]
        h_rate = dh / dt  # pixels/second

        # Only valid if bbox is growing (approaching)
        if h_rate <= 1.0:
            return None

        # Current height
        current_h = recent_h[-1]
        if current_h <= 10:
            return None

        # Approximate: TTC ~ current_height / growth_rate
        # This assumes constant approach speed (rough approximation)
        # A "full-frame" height would be ~frame_height, but we use a conservative
        # threshold to avoid overestimating
        target_h = current_h * 2.0  # Doubling as rough "very close" indicator
        ttc = (target_h - current_h) / h_rate

        if ttc < 0 or ttc > 30:
            return None

        # Confidence based on observation count and consistency
        confidence = min(0.6, n / 20.0)  # Cap at 0.6 (this method is approximate)

        return (ttc, TTCMethod.BBOX_EXPANSION, confidence)

    # Méthode B : TTC indicatif via la tendance temporelle de profondeur MiDaS.
    def _ttc_depth_trend(
        self,
        ped: TrackedPedestrian,
        relative_depth: Optional[float]
    ) -> Optional[Tuple[Optional[float], TTCMethod, float]]:
        """
        Method B: TTC from relative-depth trend.

        SEVERE LIMITATION: MiDaS relative depth values cannot be
        directly substituted into distance/speed TTC formulas.
        This method only produces a rough ordinal estimate.
        """
        depths = list(ped.history.depths)
        timestamps = list(ped.history.timestamps)

        if len(depths) < self.config.ttc_min_observations:
            return None
        if len(timestamps) < len(depths):
            return None

        n = min(10, len(depths))
        recent_d = depths[-n:]
        recent_t = timestamps[-n:]

        dt = recent_t[-1] - recent_t[0]
        if dt < 0.1:
            return None

        dd = recent_d[-1] - recent_d[0]
        d_rate = dd / dt  # relative depth change per second

        # Only valid if depth is increasing (approaching, in our normalization)
        if d_rate <= 0.005:
            return None

        current_d = recent_d[-1]
        if current_d <= 0.01:
            return None

        # Very rough estimate: how long until depth reaches 1.0 (very close)
        remaining = max(0.0, 1.0 - current_d)
        if d_rate > 0:
            ttc = remaining / d_rate
        else:
            return None

        if ttc < 0 or ttc > 30:
            return None

        # Low confidence — this is a relative-depth-based rough estimate
        confidence = min(0.4, n / 30.0)

        return (ttc, TTCMethod.DEPTH_TREND, confidence)

    # Stabilise le niveau de risque en exigeant plusieurs frames consécutives avant de changer.
    def _apply_hysteresis(
        self,
        track_id: int,
        assessment: RiskAssessment,
        frame_index: int
    ) -> RiskAssessment:
        """
        Apply hysteresis to prevent rapid risk level flickering.

        A risk level change requires `hysteresis_frames` consecutive
        frames at the new level.
        """
        if track_id not in self._risk_history:
            self._risk_history[track_id] = deque(maxlen=self.config.risk_smoothing_window)

        history = self._risk_history[track_id]
        history.append(assessment.risk_level)

        prev_risk = self._previous_risk.get(track_id, RiskLevel.LOW)

        if assessment.risk_level != prev_risk:
            # Count consecutive frames at new level
            consecutive = 0
            for lvl in reversed(history):
                if lvl == assessment.risk_level:
                    consecutive += 1
                else:
                    break

            if consecutive < self.config.hysteresis_frames:
                # Not enough evidence — keep previous level
                assessment.risk_level = prev_risk
            else:
                # Transition confirmed
                self._previous_risk[track_id] = assessment.risk_level

        return assessment

    # Décide s'il faut émettre une alerte (risque MEDIUM/HIGH et cooldown écoulé).
    def should_alert(self, assessment: RiskAssessment) -> bool:
        """
        Determine if an alert should be sent for this assessment.

        Respects the configured cooldown period.

        Args:
            assessment: Risk assessment to check.

        Returns:
            True if an alert should be emitted.
        """
        if assessment.risk_level not in (RiskLevel.HIGH, RiskLevel.MEDIUM):
            return False

        now = time.time()
        last_alert = self._last_alert_time.get(assessment.track_id, 0)

        if now - last_alert < self.config.alert_cooldown_seconds:
            return False

        self._last_alert_time[assessment.track_id] = now
        return True

    # Filtre et renvoie uniquement les évaluations en niveau de risque HIGH.
    def get_high_risk_assessments(
        self,
        assessments: List[RiskAssessment]
    ) -> List[RiskAssessment]:
        """Filter to only HIGH risk assessments."""
        return [a for a in assessments if a.risk_level == RiskLevel.HIGH]

    # Renvoie uniquement les évaluations autorisées à déclencher une alerte.
    def get_alertable_assessments(
        self,
        assessments: List[RiskAssessment]
    ) -> List[RiskAssessment]:
        """Get assessments that should trigger alerts (respecting cooldown)."""
        return [a for a in assessments if self.should_alert(a)]
