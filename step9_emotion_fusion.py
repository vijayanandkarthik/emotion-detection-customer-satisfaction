"""
============================================================
STEP 9: emotion_fusion.py
Fuse face + voice emotion predictions → Customer Satisfaction
============================================================

Run: python step9_emotion_fusion.py
"""

import numpy as np

# ─── Satisfaction Mapping ────────────────────────────────
# Maps detected emotion → satisfaction category + score
EMOTION_SATISFACTION = {
    'Happy'   : ('SATISFIED',    100),
    'Surprise': ('SATISFIED',    80),
    'Neutral' : ('AVERAGE',      50),
    'Calm'    : ('AVERAGE',      55),
    'Sad'     : ('DISSATISFIED', 20),
    'Fear'    : ('DISSATISFIED', 15),
    'Angry'   : ('DISSATISFIED', 5),
    'Disgust' : ('DISSATISFIED', 10),
}

# Canonical 7 emotions for cross-modal mapping
EMOTION_GROUPS = {
    'POSITIVE': ['Happy', 'Surprise', 'Calm'],
    'NEUTRAL' : ['Neutral'],
    'NEGATIVE': ['Sad', 'Fear', 'Angry', 'Disgust'],
}

# Weight: face detection is more reliable than voice in most environments
FACE_WEIGHT  = 0.65
VOICE_WEIGHT = 0.35


def get_emotion_group(emotion):
    """Return POSITIVE / NEUTRAL / NEGATIVE group for an emotion."""
    for group, emotions in EMOTION_GROUPS.items():
        if emotion in emotions:
            return group
    return 'NEUTRAL'


def fuse_emotions(face_emotion, face_confidence, voice_emotion, voice_confidence):
    """
    Fuse facial and voice emotion predictions using weighted confidence scores.

    Strategy:
    1. Compute weighted score for each emotion
    2. If both agree → high-confidence final result
    3. If they disagree → resolve by group (POSITIVE/NEUTRAL/NEGATIVE)
    4. Map final emotion to satisfaction level

    Args:
        face_emotion     : str, e.g. 'Happy'
        face_confidence  : float 0-100
        voice_emotion    : str, e.g. 'Sad'
        voice_confidence : float 0-100

    Returns:
        dict with final_emotion, satisfaction, score, method
    """
    face_group  = get_emotion_group(face_emotion)
    voice_group = get_emotion_group(voice_emotion)

    # Weighted scores
    face_score  = face_confidence  * FACE_WEIGHT
    voice_score = voice_confidence * VOICE_WEIGHT

    # ── Case 1: Both agree on same emotion ───────────────
    if face_emotion == voice_emotion:
        final_emotion = face_emotion
        method        = "AGREEMENT"
        combined_conf = min(100, face_score + voice_score)

    # ── Case 2: Same group (e.g., both positive) ─────────
    elif face_group == voice_group:
        # Pick the higher confidence one
        if face_score >= voice_score:
            final_emotion = face_emotion
        else:
            final_emotion = voice_emotion
        method        = "SAME_GROUP"
        combined_conf = max(face_score, voice_score)

    # ── Case 3: Conflict → dominant by weighted score ────
    else:
        if face_score >= voice_score:
            final_emotion = face_emotion
        else:
            final_emotion = voice_emotion
        method        = "CONFLICT_RESOLVED"
        combined_conf = max(face_score, voice_score) * 0.8  # reduce confidence

    # ── Map to satisfaction ───────────────────────────────
    sat_label, sat_score = EMOTION_SATISFACTION.get(
        final_emotion, ('AVERAGE', 50)
    )

    return {
        "face_emotion"     : face_emotion,
        "face_confidence"  : face_confidence,
        "voice_emotion"    : voice_emotion,
        "voice_confidence" : voice_confidence,
        "final_emotion"    : final_emotion,
        "satisfaction"     : sat_label,
        "satisfaction_score": sat_score,
        "fusion_confidence": round(combined_conf, 1),
        "fusion_method"    : method,
    }


def map_emotion_to_satisfaction(emotion):
    """Simple single-modal mapping (when only face detection is used)."""
    label, score = EMOTION_SATISFACTION.get(emotion, ('AVERAGE', 50))
    return label, score


def print_fusion_result(result):
    """Pretty-print fusion results."""
    print("\n" + "=" * 50)
    print("  EMOTION FUSION RESULT")
    print("=" * 50)
    print(f"  Face   : {result['face_emotion']:<12} ({result['face_confidence']:.0f}% confidence)")
    print(f"  Voice  : {result['voice_emotion']:<12} ({result['voice_confidence']:.0f}% confidence)")
    print(f"  Method : {result['fusion_method']}")
    print("-" * 50)
    print(f"  Final Emotion    : {result['final_emotion']}")
    print(f"  Satisfaction     : {result['satisfaction']}")
    print(f"  Satisfaction Score: {result['satisfaction_score']}/100")
    print(f"  Fusion Confidence: {result['fusion_confidence']}%")
    print("=" * 50)


# ─── Session Tracker ─────────────────────────────────────
class SatisfactionTracker:
    """
    Tracks emotion/satisfaction over a customer interaction session.
    Computes rolling statistics and generates a session report.
    """

    def __init__(self):
        self.records = []

    def log(self, emotion, satisfaction_score, timestamp=None):
        import time
        self.records.append({
            "emotion"      : emotion,
            "score"        : satisfaction_score,
            "timestamp"    : timestamp or time.time()
        })

    def get_summary(self):
        if not self.records:
            return {}
        scores   = [r["score"] for r in self.records]
        emotions = [r["emotion"] for r in self.records]
        from collections import Counter
        dominant = Counter(emotions).most_common(1)[0][0]
        avg_score = np.mean(scores)

        if avg_score >= 70:
            overall = "SATISFIED"
        elif avg_score >= 40:
            overall = "AVERAGE"
        else:
            overall = "DISSATISFIED"

        return {
            "total_readings"  : len(self.records),
            "avg_score"       : round(avg_score, 1),
            "dominant_emotion": dominant,
            "overall_satisfaction": overall,
            "emotion_counts"  : dict(Counter(emotions)),
        }

    def print_summary(self):
        s = self.get_summary()
        print("\n" + "=" * 50)
        print("  SESSION SATISFACTION REPORT")
        print("=" * 50)
        # Fix: handle empty session (no faces detected)
        if not s or s.get("total_readings", 0) == 0:
            print("  No readings recorded in this session.")
            print("  Make sure your face is visible to the webcam!")
            print("=" * 50)
            return
        print(f"  Total readings     : {s['total_readings']}")
        print(f"  Dominant emotion   : {s['dominant_emotion']}")
        print(f"  Avg. score         : {s['avg_score']}/100")
        print(f"  Overall satisfaction: {s['overall_satisfaction']}")
        print(f"\n  Emotion breakdown:")
        for em, cnt in sorted(s['emotion_counts'].items(), key=lambda x: -x[1]):
            pct = cnt / s['total_readings'] * 100
            print(f"    {em:<12}: {cnt:>3} readings ({pct:.0f}%)")
        print("=" * 50)


if __name__ == "__main__":
    # Demo: test the fusion logic
    test_cases = [
        ("Happy",   90, "Happy",   80),   # Agreement → SATISFIED
        ("Happy",   85, "Sad",     60),   # Conflict  → face wins
        ("Angry",   70, "Neutral", 65),   # Conflict  → face wins
        ("Neutral", 75, "Neutral", 80),   # Agreement → AVERAGE
        ("Sad",     40, "Angry",   90),   # Conflict  → voice wins
    ]

    for fc, ff, vc, vf in test_cases:
        result = fuse_emotions(fc, ff, vc, vf)
        print_fusion_result(result)

    # Demo: session tracking
    print("\n\n--- SESSION TRACKER DEMO ---")
    tracker = SatisfactionTracker()
    for emotion, score in [("Happy", 100), ("Neutral", 50),
                            ("Happy", 100), ("Sad", 20), ("Angry", 5)]:
        tracker.log(emotion, score)
    tracker.print_summary()
