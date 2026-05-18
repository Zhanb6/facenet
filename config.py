# Runtime model selection
DEFAULT_BACKBONE = "mobilefacenet"
CHECKPOINT_PATHS = {
    "facenet": "experiments/facenet/best.pt",
    "mobilefacenet": "experiments/mobilefacenet/best.pt",
    "efficientnet_lite0": "experiments/efficientnet_lite0/best.pt",
}
LIVE_THRESHOLDS = {
    # Stricter than the validation-accuracy thresholds stored in checkpoints.
    # These defaults intentionally prefer "Unknown" over false acceptance in
    # the interactive open-set demo.
    "facenet": 0.45,
    "mobilefacenet": 0.30,
    "efficientnet_lite0": 0.35,
}
MIN_RECOGNITION_MARGIN = 0.05

# Camera and detection
FRAME_SKIP = 15
RECOG_INTERVAL = 15
MIN_FACE_SIZE = 120

# Recognition
THRESHOLD = 0.7
USE_CHECKPOINT_THRESHOLD = True
DB_FILE_TEMPLATE = "faces_database_{backbone}.pkl"
ENROLL_SAMPLES = 5
ENROLL_SAMPLE_GAP_FRAMES = 5
ENROLL_MAX_FRAMES = 90
