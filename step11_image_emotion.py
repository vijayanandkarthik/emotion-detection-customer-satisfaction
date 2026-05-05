"""
============================================================
STEP 11: image_emotion.py
Static Image Emotion Detection — Professional Report Output
============================================================

Give any face image as input → Get detailed emotion analysis report

Usage:
  python step11_image_emotion.py --image path/to/photo.jpg
  python step11_image_emotion.py --image photo.jpg --save
  python step11_image_emotion.py --image photo.jpg --report

Examples:
  python step11_image_emotion.py --image test.jpg
  python step11_image_emotion.py --image customer.png --save --report
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.patches as mpatches
from tensorflow.keras.models import load_model
from PIL import Image
import argparse
import os
import sys
import datetime

# ─── CONFIG ──────────────────────────────────────────────
MODEL_PATH = "models/emotion_cnn_best.h5"
HAAR_CASCADE = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# Emotion → Satisfaction mapping
SATISFACTION_MAP = {
    'Happy'   : ('SATISFIED',    100, '#2ecc71'),
    'Surprise': ('SATISFIED',     80, '#27ae60'),
    'Neutral' : ('AVERAGE',       50, '#f39c12'),
    'Sad'     : ('DISSATISFIED',  20, '#e74c3c'),
    'Fear'    : ('DISSATISFIED',  15, '#c0392b'),
    'Angry'   : ('DISSATISFIED',   5, '#922b21'),
    'Disgust' : ('DISSATISFIED',  10, '#a93226'),
}

# Emotion colors for charts
EMOTION_COLORS = {
    'Happy'   : '#2ecc71',
    'Surprise': '#1abc9c',
    'Neutral' : '#95a5a6',
    'Sad'     : '#3498db',
    'Fear'    : '#9b59b6',
    'Angry'   : '#e74c3c',
    'Disgust' : '#e67e22',
}

# Emotion descriptions for the report
EMOTION_DESCRIPTIONS = {
    'Happy'   : 'The subject displays genuine happiness with upturned mouth corners and raised cheeks.',
    'Surprise': 'Wide eyes and raised eyebrows indicate an unexpected or shocking stimulus.',
    'Neutral' : 'A calm, composed expression with no strong emotional indicators present.',
    'Sad'     : 'Downturned mouth corners and drooping eyelids suggest feelings of sadness.',
    'Fear'    : 'Raised inner brows and wide eyes indicate a fearful or anxious state.',
    'Angry'   : 'Lowered brows and tightened facial muscles suggest frustration or anger.',
    'Disgust' : 'Wrinkled nose and raised upper lip indicate a feeling of disgust or displeasure.',
}

# Customer service recommendation based on emotion
RECOMMENDATIONS = {
    'Happy'   : 'Customer appears satisfied. Great time to upsell or request feedback.',
    'Surprise': 'Customer seems engaged and responsive. Capitalize on their interest.',
    'Neutral' : 'Customer is receptive. Present your offer clearly and concisely.',
    'Sad'     : 'Customer may need empathy and reassurance. Offer support and solutions.',
    'Fear'    : 'Customer appears anxious. Provide clear information and reassurance.',
    'Angry'   : 'Customer is dissatisfied. Listen actively, apologize, and resolve quickly.',
    'Disgust' : 'Customer is displeased. Acknowledge concern and offer immediate remedy.',
}


# ──────────────────────────────────────────────────────────
# CORE DETECTION
# ──────────────────────────────────────────────────────────

def load_emotion_model():
    """Load the trained CNN model."""
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model not found at {MODEL_PATH}")
        print("Please run step5_train_model.py first!")
        sys.exit(1)
    return load_model(MODEL_PATH)


def detect_faces(image_bgr):
    """Detect all faces in the image using Haar Cascade."""
    face_cascade = cv2.CascadeClassifier(HAAR_CASCADE)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(48, 48)
    )
    return faces, gray


def predict_emotion(model, face_roi_gray):
    """Predict emotion from a grayscale face ROI."""
    face = cv2.resize(face_roi_gray, (48, 48))
    face = face.astype("float32") / 255.0
    face = np.expand_dims(face, axis=-1)
    face = np.expand_dims(face, axis=0)
    predictions = model.predict(face, verbose=0)[0]
    emotion_idx  = np.argmax(predictions)
    emotion_name = EMOTIONS[emotion_idx]
    confidence   = predictions[emotion_idx] * 100
    return emotion_name, confidence, predictions


def get_image_details(image_path, image_bgr):
    """Extract metadata and image details."""
    stat      = os.stat(image_path)
    pil_img   = Image.open(image_path)
    h, w      = image_bgr.shape[:2]
    size_kb   = stat.st_size / 1024
    mode      = pil_img.mode
    fmt       = pil_img.format or os.path.splitext(image_path)[1].upper().replace('.', '')
    return {
        "filename"    : os.path.basename(image_path),
        "filepath"    : os.path.abspath(image_path),
        "format"      : fmt,
        "mode"        : mode,
        "width"       : w,
        "height"      : h,
        "size_kb"     : round(size_kb, 2),
        "analyzed_at" : datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


# ──────────────────────────────────────────────────────────
# PROFESSIONAL REPORT GENERATOR
# ──────────────────────────────────────────────────────────

def generate_report(image_path, results, image_details, save=False):
    """
    Generate a professional emotion analysis report with:
    - Annotated image with face bounding boxes
    - Emotion probability bar chart
    - Satisfaction gauge
    - Image metadata
    - Written analysis
    """

    image_bgr = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    # ── Figure setup ─────────────────────────────────────
    fig = plt.figure(figsize=(18, 12), facecolor='#0d1117')
    fig.patch.set_facecolor('#0d1117')

    gs = gridspec.GridSpec(
        3, 3,
        figure=fig,
        hspace=0.45,
        wspace=0.35,
        left=0.04, right=0.97,
        top=0.91, bottom=0.05
    )

    # ── Title header ─────────────────────────────────────
    fig.text(
        0.5, 0.965,
        '⬡  EMOTION DETECTION ANALYSIS REPORT  ⬡',
        ha='center', va='center',
        fontsize=20, fontweight='bold',
        color='#00d4ff',
        fontfamily='monospace'
    )
    fig.text(
        0.5, 0.938,
        f'Generated: {image_details["analyzed_at"]}   |   '
        f'Model: CNN (FER-2013)   |   '
        f'File: {image_details["filename"]}',
        ha='center', va='center',
        fontsize=9, color='#8b949e',
        fontfamily='monospace'
    )

    # Divider line
    fig.add_artist(plt.Line2D(
        [0.04, 0.97], [0.925, 0.925],
        transform=fig.transFigure,
        color='#21262d', linewidth=1.5
    ))

    # ── Panel 1: Annotated Image ──────────────────────────
    ax_img = fig.add_subplot(gs[0:2, 0])
    ax_img.set_facecolor('#161b22')

    # Draw annotated image
    annotated = image_rgb.copy()
    for res in results:
        x, y, w, h   = res['bbox']
        emotion       = res['emotion']
        conf          = res['confidence']
        sat, score, sat_color = SATISFACTION_MAP[emotion]
        color_hex     = EMOTION_COLORS[emotion]

        # Convert hex to BGR for OpenCV
        color_rgb = tuple(int(color_hex.lstrip('#')[i:i+2], 16) for i in (0, 2, 4))

        # Draw bounding box
        cv2.rectangle(annotated, (x, y), (x+w, y+h), color_rgb, 3)

        # Label background
        label = f"{emotion} {conf:.1f}%"
        cv2.rectangle(annotated, (x, y-35), (x+w, y), color_rgb, -1)
        cv2.putText(annotated, label, (x+5, y-10),
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1)

        # Satisfaction tag below box
        cv2.rectangle(annotated, (x, y+h), (x+w, y+h+30), color_rgb, -1)
        cv2.putText(annotated, sat, (x+5, y+h+22),
                    cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)

    ax_img.imshow(annotated)
    ax_img.set_title('◈  FACE DETECTION & EMOTION CLASSIFICATION',
                      color='#58a6ff', fontsize=10,
                      fontweight='bold', pad=10, fontfamily='monospace')
    ax_img.axis('off')

    # Face count badge
    n_faces = len(results)
    ax_img.text(0.02, 0.97,
                f'  {n_faces} FACE{"S" if n_faces != 1 else ""} DETECTED  ',
                transform=ax_img.transAxes,
                fontsize=8, color='#0d1117',
                fontweight='bold', fontfamily='monospace',
                va='top',
                bbox=dict(boxstyle='round,pad=0.3',
                          facecolor='#58a6ff', edgecolor='none'))

    # ── Panel 2: Probability Bar Chart ───────────────────
    ax_bar = fig.add_subplot(gs[0, 1])
    ax_bar.set_facecolor('#161b22')

    if results:
        probs  = results[0]['predictions'] * 100
        colors = [EMOTION_COLORS[e] for e in EMOTIONS]
        bars   = ax_bar.barh(EMOTIONS, probs, color=colors,
                              edgecolor='#21262d', linewidth=0.8, height=0.6)

        for bar, prob in zip(bars, probs):
            ax_bar.text(
                min(prob + 1, 95), bar.get_y() + bar.get_height()/2,
                f'{prob:.1f}%',
                va='center', ha='left',
                color='white', fontsize=8,
                fontfamily='monospace', fontweight='bold'
            )

        ax_bar.set_xlim(0, 105)
        ax_bar.set_xlabel('Confidence (%)', color='#8b949e',
                           fontsize=8, fontfamily='monospace')
        ax_bar.tick_params(colors='#8b949e', labelsize=8)
        ax_bar.spines['bottom'].set_color('#21262d')
        ax_bar.spines['left'].set_color('#21262d')
        ax_bar.spines['top'].set_visible(False)
        ax_bar.spines['right'].set_visible(False)
        ax_bar.set_facecolor('#161b22')
        for label in ax_bar.get_yticklabels():
            label.set_color('#c9d1d9')
            label.set_fontfamily('monospace')

    ax_bar.set_title('◈  EMOTION PROBABILITY DISTRIBUTION',
                      color='#58a6ff', fontsize=9,
                      fontweight='bold', pad=10, fontfamily='monospace')

    # ── Panel 3: Satisfaction Gauge ───────────────────────
    ax_gauge = fig.add_subplot(gs[0, 2])
    ax_gauge.set_facecolor('#161b22')
    ax_gauge.set_xlim(0, 10)
    ax_gauge.set_ylim(0, 10)
    ax_gauge.axis('off')
    ax_gauge.set_title('◈  SATISFACTION SCORE',
                        color='#58a6ff', fontsize=9,
                        fontweight='bold', pad=10, fontfamily='monospace')

    if results:
        emotion      = results[0]['emotion']
        sat, score, sat_color = SATISFACTION_MAP[emotion]

        # Outer ring
        circle_bg = plt.Circle((5, 4.5), 3.2,
                                color='#21262d', zorder=1)
        ax_gauge.add_patch(circle_bg)

        # Score arc (simplified as filled circle with score)
        circle_fill = plt.Circle((5, 4.5), 2.8,
                                  color=sat_color, alpha=0.15, zorder=2)
        ax_gauge.add_patch(circle_fill)

        circle_border = plt.Circle((5, 4.5), 2.8,
                                    color=sat_color,
                                    fill=False, linewidth=4, zorder=3)
        ax_gauge.add_patch(circle_border)

        # Score text
        ax_gauge.text(5, 5.2, f'{score}',
                       ha='center', va='center',
                       fontsize=36, fontweight='bold',
                       color=sat_color, fontfamily='monospace', zorder=4)
        ax_gauge.text(5, 4.0, '/100',
                       ha='center', va='center',
                       fontsize=13, color='#8b949e',
                       fontfamily='monospace', zorder=4)
        ax_gauge.text(5, 2.8, sat,
                       ha='center', va='center',
                       fontsize=11, fontweight='bold',
                       color=sat_color, fontfamily='monospace', zorder=4)

        # Emotion label
        ax_gauge.text(5, 1.2,
                       f'Primary Emotion: {emotion}',
                       ha='center', va='center',
                       fontsize=9, color='#c9d1d9',
                       fontfamily='monospace', zorder=4)

    # ── Panel 4: Written Analysis ─────────────────────────
    ax_analysis = fig.add_subplot(gs[1, 1:])
    ax_analysis.set_facecolor('#161b22')
    ax_analysis.axis('off')
    ax_analysis.set_title('◈  EMOTION ANALYSIS',
                            color='#58a6ff', fontsize=9,
                            fontweight='bold', pad=10, fontfamily='monospace')

    if results:
        emotion = results[0]['emotion']
        conf    = results[0]['confidence']
        sat, score, sat_color = SATISFACTION_MAP[emotion]
        desc    = EMOTION_DESCRIPTIONS[emotion]
        rec     = RECOMMENDATIONS[emotion]

        analysis_lines = [
            ('CLASSIFICATION RESULT', '#58a6ff', 9, 'bold'),
            (f'  Primary Emotion   :  {emotion}', '#c9d1d9', 9, 'normal'),
            (f'  Confidence Level  :  {conf:.2f}%', '#c9d1d9', 9, 'normal'),
            (f'  Satisfaction Level:  {sat}  ({score}/100)', sat_color, 9, 'bold'),
            ('', '#c9d1d9', 6, 'normal'),
            ('BEHAVIORAL ANALYSIS', '#58a6ff', 9, 'bold'),
            (f'  {desc}', '#c9d1d9', 9, 'normal'),
            ('', '#c9d1d9', 6, 'normal'),
            ('CUSTOMER SERVICE RECOMMENDATION', '#58a6ff', 9, 'bold'),
            (f'  {rec}', '#c9d1d9', 9, 'normal'),
        ]

        y_pos = 0.92
        for text, color, size, weight in analysis_lines:
            ax_analysis.text(
                0.02, y_pos, text,
                transform=ax_analysis.transAxes,
                fontsize=size, color=color,
                fontweight=weight, fontfamily='monospace',
                va='top'
            )
            y_pos -= 0.13

    # ── Panel 5: Image Metadata ───────────────────────────
    ax_meta = fig.add_subplot(gs[2, 0])
    ax_meta.set_facecolor('#161b22')
    ax_meta.axis('off')
    ax_meta.set_title('◈  IMAGE METADATA',
                       color='#58a6ff', fontsize=9,
                       fontweight='bold', pad=10, fontfamily='monospace')

    meta_lines = [
        ('Filename',    image_details['filename']),
        ('Format',      image_details['format']),
        ('Dimensions',  f"{image_details['width']} × {image_details['height']} px"),
        ('File Size',   f"{image_details['size_kb']} KB"),
        ('Color Mode',  image_details['mode']),
        ('Analyzed At', image_details['analyzed_at']),
        ('Faces Found', str(len(results))),
        ('Model Used',  'CNN — FER-2013'),
    ]

    y_pos = 0.90
    for key, val in meta_lines:
        ax_meta.text(0.03, y_pos, f'{key:<14}:',
                      transform=ax_meta.transAxes,
                      fontsize=8, color='#58a6ff',
                      fontfamily='monospace', va='top')
        ax_meta.text(0.52, y_pos, val,
                      transform=ax_meta.transAxes,
                      fontsize=8, color='#c9d1d9',
                      fontfamily='monospace', va='top')
        y_pos -= 0.115

    # ── Panel 6: All Faces Summary (if multiple) ─────────
    ax_summary = fig.add_subplot(gs[2, 1:])
    ax_summary.set_facecolor('#161b22')
    ax_summary.axis('off')
    ax_summary.set_title('◈  DETECTION SUMMARY',
                          color='#58a6ff', fontsize=9,
                          fontweight='bold', pad=10, fontfamily='monospace')

    if results:
        headers = ['Face #', 'Emotion', 'Confidence', 'Satisfaction', 'Score']
        col_x   = [0.02, 0.18, 0.38, 0.58, 0.82]

        # Header row
        for hdr, cx in zip(headers, col_x):
            ax_summary.text(cx, 0.88, hdr,
                             transform=ax_summary.transAxes,
                             fontsize=8, color='#58a6ff',
                             fontweight='bold', fontfamily='monospace')

        # Divider
        ax_summary.plot([0.01, 0.99], [0.82, 0.82],
                        color='#21262d', linewidth=1,
                        transform=ax_summary.transAxes)

        y_row = 0.72
        for i, res in enumerate(results):
            emotion       = res['emotion']
            conf          = res['confidence']
            sat, score, sat_color = SATISFACTION_MAP[emotion]
            row_data      = [
                f'Face {i+1}', emotion,
                f'{conf:.2f}%', sat, f'{score}/100'
            ]
            row_colors    = [
                '#c9d1d9', EMOTION_COLORS[emotion],
                '#c9d1d9', sat_color, sat_color
            ]
            for val, cx, col in zip(row_data, col_x, row_colors):
                ax_summary.text(
                    cx, y_row, val,
                    transform=ax_summary.transAxes,
                    fontsize=8, color=col,
                    fontfamily='monospace', fontweight='bold'
                )
            y_row -= 0.13

        # Overall summary if multiple faces
        if len(results) > 1:
            avg_score = np.mean([SATISFACTION_MAP[r['emotion']][1] for r in results])
            overall   = 'SATISFIED' if avg_score >= 70 else \
                        'AVERAGE'   if avg_score >= 40 else 'DISSATISFIED'
            ax_summary.text(
                0.02, 0.08,
                f'Overall Group Satisfaction: {overall}  '
                f'(Average Score: {avg_score:.0f}/100)',
                transform=ax_summary.transAxes,
                fontsize=9, color='#f0f0f0',
                fontweight='bold', fontfamily='monospace'
            )
    else:
        ax_summary.text(
            0.5, 0.5,
            'No faces detected in the image.\n'
            'Try an image with a clear frontal face.',
            transform=ax_summary.transAxes,
            fontsize=10, color='#e74c3c',
            ha='center', va='center',
            fontfamily='monospace'
        )

    # ── Footer ────────────────────────────────────────────
    fig.text(
        0.5, 0.022,
        'Emotion Detection System  |  CNN Model trained on FER-2013  |  '
        'For Customer Satisfaction Analysis',
        ha='center', fontsize=8,
        color='#484f58', fontfamily='monospace'
    )

    plt.suptitle('')

    # ── Save or Show ──────────────────────────────────────
    os.makedirs("outputs", exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = os.path.splitext(image_details['filename'])[0]

    if save:
        out_path = f"outputs/emotion_report_{base_name}_{timestamp}.png"
        plt.savefig(out_path, dpi=180, bbox_inches='tight',
                    facecolor='#0d1117')
        print(f"\nReport saved → {out_path}")

    plt.show()
    return fig


# ──────────────────────────────────────────────────────────
# TEXT REPORT (--report flag)
# ──────────────────────────────────────────────────────────

def print_text_report(image_details, results):
    """Print a clean text-based report to the terminal."""
    line = "=" * 60

    print(f"\n{line}")
    print(f"  EMOTION DETECTION ANALYSIS REPORT")
    print(f"  {image_details['analyzed_at']}")
    print(f"{line}")

    print(f"\n  IMAGE DETAILS")
    print(f"  {'─'*40}")
    print(f"  File       : {image_details['filename']}")
    print(f"  Format     : {image_details['format']}")
    print(f"  Dimensions : {image_details['width']} × {image_details['height']} px")
    print(f"  Size       : {image_details['size_kb']} KB")
    print(f"  Faces Found: {len(results)}")

    if not results:
        print(f"\n  ⚠ No faces detected in this image.")
        print(f"  Try an image with a clear, frontal face.")
        print(f"\n{line}\n")
        return

    for i, res in enumerate(results):
        emotion = res['emotion']
        conf    = res['confidence']
        sat, score, _ = SATISFACTION_MAP[emotion]
        probs   = res['predictions']

        print(f"\n  FACE {i+1} ANALYSIS")
        print(f"  {'─'*40}")
        print(f"  The given image is classified under the")
        print(f"  emotion of  :  {emotion.upper()}")
        print(f"  Confidence  :  {conf:.2f}%")
        print(f"  Satisfaction:  {sat} ({score}/100)")
        print(f"\n  Emotion Probabilities:")
        for em, prob in sorted(zip(EMOTIONS, probs),
                                key=lambda x: -x[1]):
            bar   = '█' * int(prob * 30)
            space = '░' * (30 - int(prob * 30))
            print(f"    {em:<10}: {bar}{space} {prob*100:5.1f}%")

        print(f"\n  Analysis    : {EMOTION_DESCRIPTIONS[emotion]}")
        print(f"  Recommendation: {RECOMMENDATIONS[emotion]}")

    if len(results) > 1:
        avg  = np.mean([SATISFACTION_MAP[r['emotion']][1] for r in results])
        ovr  = 'SATISFIED' if avg >= 70 else \
               'AVERAGE'   if avg >= 40 else 'DISSATISFIED'
        print(f"\n  GROUP SUMMARY")
        print(f"  {'─'*40}")
        print(f"  Total Faces          : {len(results)}")
        print(f"  Average Score        : {avg:.0f}/100")
        print(f"  Overall Satisfaction : {ovr}")

    print(f"\n{line}\n")


# ──────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────

def analyze_image(image_path, save=False, report=False):
    """Full pipeline: load image → detect faces → predict → report."""

    # Validate input
    if not os.path.exists(image_path):
        print(f"ERROR: Image not found: {image_path}")
        sys.exit(1)

    print(f"\nLoading model...")
    model = load_emotion_model()

    print(f"Analyzing image: {image_path}")
    image_bgr = cv2.imread(image_path)

    if image_bgr is None:
        print(f"ERROR: Cannot read image. Check file format.")
        sys.exit(1)

    # Get image details
    image_details = get_image_details(image_path, image_bgr)

    # Detect faces
    faces, gray = detect_faces(image_bgr)
    print(f"Faces detected: {len(faces)}")

    # Predict emotion for each face
    results = []
    for i, (x, y, w, h) in enumerate(faces):
        face_roi        = gray[y:y+h, x:x+w]
        emotion, conf, preds = predict_emotion(model, face_roi)
        results.append({
            'face_id'    : i + 1,
            'bbox'       : (x, y, w, h),
            'emotion'    : emotion,
            'confidence' : conf,
            'predictions': preds,
        })
        print(f"  Face {i+1}: {emotion} ({conf:.2f}%)")

    # Print text report
    print_text_report(image_details, results)

    # Generate visual report
    generate_report(image_path, results, image_details, save=save)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Emotion Detection from Static Image — Professional Report"
    )
    parser.add_argument(
        "--image", required=True,
        help="Path to input image (jpg, png, bmp)"
    )
    parser.add_argument(
        "--save", action="store_true",
        help="Save the report as PNG to outputs/ folder"
    )
    parser.add_argument(
        "--report", action="store_true",
        help="Print detailed text report to terminal"
    )

    args = parser.parse_args()
    analyze_image(args.image, save=args.save, report=args.report)
