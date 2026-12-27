"""Private local demo. Default mode tests the pipeline without opening a camera."""
from pathlib import Path
import argparse, json, time
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent / "model"
DEST = Path(__file__).resolve().parent / "recordings"
TITLE = "Hand landmarks | Local preview"
W, H = 960, 540


def features(res):
    hands = np.zeros((2, 21, 3), np.float32)
    sides = np.zeros(2, np.float32)
    extra = np.zeros((2, 5), np.float32)
    for i, info in enumerate((res.multi_handedness or [])[:2] if res.multi_hand_landmarks else []):
        sides[i] = info.classification[0].label == 'Right'
    for i, hand in enumerate((res.multi_hand_landmarks or [])[:2]):
        xyz = np.array([(p.x, p.y, p.z) for p in hand.landmark], np.float32)
        local = xyz - xyz[0]
        extra[i, :3] = xyz.mean(axis=0)
        extra[i, 3] = np.linalg.norm(local[12])
        extra[i, 4] = np.mean([np.linalg.norm(local[k]) for k in (8, 12, 16, 20)])
        hands[i] = local / (np.linalg.norm(local[5]) or 1)
    return np.concatenate((hands.ravel(), sides, extra.ravel()))


def render(res, edges, status, progress=0):
    # Construct every displayed and recorded pixel on a new blank canvas.
    out = np.full((H, W, 3), (32, 24, 17), np.uint8)
    def label(s, pos, scale, color=(245, 244, 235)):
        cv2.putText(out, s, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)
    label("ISOLATED SIGN RECOGNITION", (32, 43), .72)
    label("MediaPipe   /   LSTM   /   18 signs", (565, 42), .58, (186, 177, 156))
    for i, hand in enumerate(res.multi_hand_landmarks or []):
        pts = [(int(230 + (1-p.x)*500), int(62+p.y*375)) for p in hand.landmark]
        color = [(191, 226, 61), (75, 179, 255)][i]
        for a, b in edges:
            cv2.line(out, pts[a], pts[b], color, 3, cv2.LINE_AA)
        for pt in pts:
            cv2.circle(out, pt, 5, (248, 247, 231), -1, cv2.LINE_AA)
    label(status, (32, 490), .85)
    cv2.rectangle(out, (32, 514), (928, 519), (73, 59, 48), -1)
    if progress:
        cv2.rectangle(out, (32, 514), (32+int(896*progress), 519), (191, 226, 61), -1)
    return out


def save(frames, result, fps):
    DEST.mkdir(exist_ok=True)
    path = DEST / f"sign-v2-{time.time_ns()}.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
    if not writer.isOpened():
        raise RuntimeError("MP4 encoder unavailable")
    try:
        for frame in frames:
            writer.write(frame)
        for _ in range(round(2*fps)):
            writer.write(result)
    finally:
        writer.release()
    print("Local skeleton recording:", path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", action="store_true", help="Start interactive local recording")
    parser.add_argument("--model-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    import mediapipe as mp
    from tensorflow.keras.models import load_model
    labels = json.loads((args.model_dir/'label_map.json').read_text())
    names = {v:k for k,v in labels.items()}
    model = load_model(args.model_dir/'best.h5', compile=False)
    assert model.input_shape == (None, 90, 138) and model.output_shape == (None, 18)
    assert set(names) == set(range(18))
    print("Vocabulary:", ", ".join(labels))
    api = mp.solutions.hands
    with api.Hands(max_num_hands=2, min_detection_confidence=.5, min_tracking_confidence=.5) as detector:
        blank = detector.process(np.zeros((480,640,3), np.uint8))
        assert render(blank, api.HAND_CONNECTIONS, "Test").shape == (H,W,3)
        probs = model(np.tile(features(blank), (1,90,1)), training=False).numpy()
        assert np.isfinite(probs).all() and np.isclose(probs.sum(), 1)
        print("Camera-free test passed.", flush=True)
        if not args.camera:
            return
        if input("Type START to enable webcam. Only skeletons will be saved: ").strip() != "START":
            return
        cap = cv2.VideoCapture(0)
        try:
            if not cap.isOpened():
                raise RuntimeError("Camera unavailable")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
            start = None
            frames, seq = [], []
            message = "ENTER   Record one sign      ESC   Exit"
            while True:
                ok, raw = cap.read()
                if not ok:
                    raise RuntimeError("Camera read failed")
                res = detector.process(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB))
                del raw
                now = time.monotonic()
                if start is None:
                    view = render(res, api.HAND_CONNECTIONS, message)
                elif now < start:
                    view = render(res, api.HAND_CONNECTIONS, f"Ready   {int(start-now)+1}")
                else:
                    if not seq:
                        first = now
                    seq.append(features(res))
                    view = render(res, api.HAND_CONNECTIONS, f"Capturing   {len(seq)} / 90", len(seq)/90)
                    frames.append(view)
                    if len(seq) == 90:
                        if any(np.any(x[:126]) for x in seq):
                            pred = model(np.array([seq]), training=False).numpy()[0]
                            message = f"Prediction   {names[int(pred.argmax())].upper()}    |    score {pred.max():.2f}"
                            view = render(res, api.HAND_CONNECTIONS, message, 1)
                            save(frames, view, float(np.clip(89/max(now-first,.001),1,60)))
                            message = f"{names[int(pred.argmax())].upper()}   |   Saved. ENTER again or ESC to exit"
                        else:
                            message = "No hands detected. Press ENTER to retry."
                        start, frames, seq = None, [], []
                cv2.imshow(TITLE, view)
                key = cv2.waitKey(1) & 255
                if key == 27 or cv2.getWindowProperty(TITLE,cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == 13 and start is None:
                    start = time.monotonic()+2
        finally:
            cap.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
