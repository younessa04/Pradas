"""
Tests for PRADAS Stage-2 Pedestrian Attribute Classifier, adaptive pinhole height,
and Euro NCAP Child VRU risk prioritization.
"""

import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config.settings import AttributeConfig, DepthConfig, RiskConfig
from src.attribute_classifier import (
    PedestrianAttribute,
    PedestrianAttributeClassifier,
    PedestrianCategory,
)
from src.depth_estimator import MiDaSDepthEstimator
from src.intent_analyzer import IntentResult, IntentState
from src.risk_ttc_engine import PedestrianRiskEngine, RiskLevel
from src.tracker import TrackedPedestrian


class DummyAttributeClassifier(PedestrianAttributeClassifier):
    """Subclass with mocked batched inference (avoids downloading HF weights in unit tests)."""

    def __init__(self, config=None, scripted_probs=None):
        super().__init__(config=config)
        self._initialized = True
        self.calls = 0
        self.scripted_probs = list(scripted_probs or [])

    def classify_crops(self, crops):
        self.calls += 1
        out = []
        for idx, _ in enumerate(crops):
            if self.scripted_probs:
                p = self.scripted_probs.pop(0)
            else:
                p = {"HOMME": 0.70, "FEMME": 0.20, "ENFANT": 0.10}
            out.append(p)
        return out


class TestAttributeClassifierUnit:
    """Unit tests for PedestrianAttributeClassifier logic."""

    def test_height_mapping(self):
        clf = PedestrianAttributeClassifier(AttributeConfig())
        assert clf.get_expected_height(PedestrianCategory.HOMME) == 1.72
        assert clf.get_expected_height(PedestrianCategory.FEMME) == 1.59
        assert clf.get_expected_height(PedestrianCategory.ENFANT) == 1.30
        assert clf.get_expected_height(PedestrianCategory.INCONNU) == 1.70

    def test_min_crop_height_filtering(self):
        clf = DummyAttributeClassifier(AttributeConfig(min_crop_height=100, min_crop_width=36))
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        # Too short (height = 80 < 100) -> skipped, stays INCONNU
        small_ped = TrackedPedestrian(
            track_id=1,
            bbox=[100.0, 200.0, 150.0, 280.0],
            confidence=0.85,
            frame_index=1,
            last_seen_frame=1,
        )
        res = clf.classify_tracked(frame, [small_ped], frame_index=1)
        assert clf.calls == 0
        assert res[1].category == PedestrianCategory.INCONNU
        assert res[1].estimated_height_m == 1.70

    def test_confidence_threshold_and_category_assignment(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        ped = TrackedPedestrian(
            track_id=2,
            bbox=[100.0, 100.0, 200.0, 300.0],
            confidence=0.90,
            frame_index=1,
            last_seen_frame=1,
        )

        # Below confidence_threshold (0.55) -> INCONNU
        clf_low = DummyAttributeClassifier(
            AttributeConfig(confidence_threshold=0.55, min_margin=0.15),
            scripted_probs=[{"HOMME": 0.48, "FEMME": 0.30, "ENFANT": 0.22}],
        )
        res_low = clf_low.classify_tracked(frame, [ped], frame_index=1)
        assert res_low[2].category == PedestrianCategory.INCONNU
        assert res_low[2].estimated_height_m == 1.70

        # Above threshold & margin -> ENFANT with 1.30m
        clf_child = DummyAttributeClassifier(
            AttributeConfig(confidence_threshold=0.55, min_margin=0.15),
            scripted_probs=[{"HOMME": 0.10, "FEMME": 0.15, "ENFANT": 0.75}],
        )
        res_child = clf_child.classify_tracked(frame, [ped], frame_index=1)
        assert res_child[2].category == PedestrianCategory.ENFANT
        assert res_child[2].estimated_height_m == 1.30
        assert pytest.approx(res_child[2].confidence, 0.01) == 0.75

    def test_margin_threshold_rejects_ambiguous_crop(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        ped = TrackedPedestrian(
            track_id=3,
            bbox=[100.0, 100.0, 200.0, 300.0],
            confidence=0.90,
            frame_index=1,
            last_seen_frame=1,
        )
        # Top1=0.56 >= 0.55, but Top2=0.44 -> margin 0.12 < 0.15 -> rejected as INCONNU
        clf = DummyAttributeClassifier(
            AttributeConfig(confidence_threshold=0.55, min_margin=0.15),
            scripted_probs=[{"HOMME": 0.44, "FEMME": 0.56, "ENFANT": 0.00}],
        )
        res = clf.classify_tracked(frame, [ped], frame_index=1)
        assert res[3].category == PedestrianCategory.INCONNU
        assert res[3].estimated_height_m == 1.70

    def test_extract_crop_letterboxes_tall_box_to_square(self):
        clf = PedestrianAttributeClassifier(AttributeConfig(min_crop_height=100, min_crop_width=36))
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        # Paint distinct red/orange band at the top/head region (y in 100..135)
        frame[100:135, 200:260] = (20, 80, 230)  # BGR

        crop = clf._extract_crop(frame, [200.0, 100.0, 260.0, 280.0])  # 60x180 tall bbox
        assert crop is not None
        assert crop.size[0] == crop.size[1]  # Square letterboxed canvas
        arr = np.array(crop)
        # Head region pixels must be preserved (red channel ~ 230 near top of cropped subject)
        assert arr[:, :, 0].max() >= 200

    def test_temporal_caching_and_reclassify_interval(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        cfg = AttributeConfig(
            reclassify_interval=5,
            max_samples_per_track=2,
            confidence_threshold=0.55,
            min_margin=0.15,
        )
        clf = DummyAttributeClassifier(
            cfg,
            scripted_probs=[
                {"HOMME": 0.60, "FEMME": 0.30, "ENFANT": 0.10},
                {"HOMME": 0.80, "FEMME": 0.10, "ENFANT": 0.10},
                {"HOMME": 0.05, "FEMME": 0.90, "ENFANT": 0.05},  # Should NEVER be consumed (max_samples=2)
            ],
        )

        # Frame 1 -> classified (sample 1)
        ped = TrackedPedestrian(track_id=10, bbox=[50.0, 50.0, 150.0, 250.0], confidence=0.9, frame_index=1, last_seen_frame=1)
        r1 = clf.classify_tracked(frame, [ped], frame_index=1)
        assert clf.calls == 1
        assert r1[10].samples_count == 1
        assert r1[10].category == PedestrianCategory.HOMME

        # Frame 3 -> cached (interval=5 not reached)
        ped.last_seen_frame = 3
        r3 = clf.classify_tracked(frame, [ped], frame_index=3)
        assert clf.calls == 1
        assert r3[10].samples_count == 1

        # Frame 6 -> reclassified (sample 2) and averaged (0.6+0.8)/2 = 0.7
        ped.last_seen_frame = 6
        r6 = clf.classify_tracked(frame, [ped], frame_index=6)
        assert clf.calls == 2
        assert r6[10].samples_count == 2
        assert pytest.approx(r6[10].probabilities["HOMME"], 0.01) == 0.70

        # Frame 20 -> max_samples_per_track=2 reached, no more inference calls
        ped.last_seen_frame = 20
        r20 = clf.classify_tracked(frame, [ped], frame_index=20)
        assert clf.calls == 2
        assert r20[10].category == PedestrianCategory.HOMME

        # Reset clears cache
        clf.reset()
        assert len(clf._track_state) == 0


class TestAdaptiveDepthAndChildRisk:
    """Integration tests for adaptive pinhole height and Euro NCAP child priority."""

    def test_adaptive_pinhole_distance(self):
        estimator = MiDaSDepthEstimator(DepthConfig())
        bbox = [100.0, 200.0, 180.0, 380.0]  # bh = 180px on 720p frame -> fy = 648px
        d_adult = estimator.get_metric_distance(None, bbox=bbox, frame_height=720, expected_height_m=1.72)
        d_child = estimator.get_metric_distance(None, bbox=bbox, frame_height=720, expected_height_m=1.30)

        assert d_adult is not None and d_child is not None
        assert pytest.approx(d_adult, 0.1) == round((1.72 * 648.0) / 180.0, 1)  # ~6.2m
        assert pytest.approx(d_child, 0.1) == round((1.30 * 648.0) / 180.0, 1)  # ~4.7m
        assert d_child < d_adult

    def test_child_priority_risk_boost(self):
        cfg = RiskConfig(hysteresis_frames=1, high_risk_threshold=0.7, medium_risk_threshold=0.4)
        engine = PedestrianRiskEngine(risk_config=cfg)

        ped = TrackedPedestrian(
            track_id=5,
            bbox=[250.0, 250.0, 310.0, 420.0],
            confidence=0.90,
            frame_index=10,
            track_age=10,
            last_seen_frame=10,
        )
        intent = IntentResult(
            track_id=5,
            state=IntentState.MOVING,
            confidence=0.7,
            in_danger_zone=False,
            approaching_danger_zone=True,
        )

        # Adult assessment at 7.0m approaching danger zone
        attr_adult = PedestrianAttribute(track_id=5, category=PedestrianCategory.HOMME, confidence=0.8, estimated_height_m=1.72)
        res_adult = engine.assess([ped], {5: intent}, {5: 0.3}, {5: 7.0}, 10, attributes={5: attr_adult})

        # Fresh engine for Child assessment under identical geometry
        engine_child = PedestrianRiskEngine(risk_config=cfg)
        attr_child = PedestrianAttribute(track_id=5, category=PedestrianCategory.ENFANT, confidence=0.8, estimated_height_m=1.30)
        res_child = engine_child.assess([ped], {5: intent}, {5: 0.3}, {5: 7.0}, 10, attributes={5: attr_child})

        assert res_child[0].pedestrian_category == "ENFANT"
        assert res_child[0].expected_height_m == 1.30
        assert "VULNERABLE_CHILD_PRIORITY" in res_child[0].reason_codes
        assert res_child[0].risk_score > res_adult[0].risk_score

    def test_closeup_truncated_webcam_distance(self):
        estimator = MiDaSDepthEstimator(DepthConfig())
        # Close-up webcam bbox (cut off at bottom edge of 480p frame, wide aspect > 0.60)
        bbox = [60.0, 150.0, 580.0, 475.0]
        dist = estimator.get_metric_distance(
            relative_depth=0.35,  # Noisy frame-normalized MiDaS depth on close-up
            bbox=bbox,
            frame_height=480,
            expected_height_m=1.72,
        )
        assert dist is not None
        assert dist < 1.5

        # Verify that this close-up distance triggers HIGH risk in PedestrianRiskEngine
        engine = PedestrianRiskEngine(
            risk_config=RiskConfig(hysteresis_frames=1, high_risk_threshold=0.7, medium_risk_threshold=0.4)
        )
        ped = TrackedPedestrian(
            track_id=3,
            bbox=bbox,
            confidence=0.80,
            frame_index=10,
            track_age=10,
            last_seen_frame=10,
        )
        intent = IntentResult(track_id=3, state=IntentState.STATIONARY, confidence=0.7, in_danger_zone=True)
        res = engine.assess([ped], {3: intent}, {3: 0.35}, {3: dist}, 10)
        assert res[0].risk_level == RiskLevel.HIGH
        assert "CRITICAL_PROXIMITY (<2m)" in res[0].reason_codes
