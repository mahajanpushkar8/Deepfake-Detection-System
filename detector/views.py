import numpy as np
from PIL import Image
from django.shortcuts import render
from keras.models import load_model
import os
from django.core.files.storage import FileSystemStorage

from .video_utils import predict_video
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import User
from django.shortcuts import redirect
from django.contrib.auth.forms import AuthenticationForm



from .forms import RegisterForm


def register_view(request):
    if request.method == "POST":
        form = RegisterForm(request.POST)
        if form.is_valid():
            user = form.save()
            messages.success(request, "✅ Registration successful! You can start using DeepShield AI.")
            
            login(request, user)
            return redirect("login")
        else:
            messages.error(request, "⚠️ Please fix the errors below and submit again.")
    else:
        form = RegisterForm()

    return render(request, "register.html", {"register_form": form})

def login_view(request):
    if request.method == "POST":
        form = AuthenticationForm(request, data=request.POST)
        if form.is_valid():
            user = form.get_user()
            login(request, user)
            messages.success(request, f"✅ Welcome back, {user.username}!")
            return redirect("home")   # change redirect if you want
        else:
            messages.error(request, "❌ Invalid username or password. Please try again.")
    else:
        form = AuthenticationForm()

    return render(request, "login.html", {"login_form": form})


def logout_view(request):
    logout(request)
    return redirect("login")


# ================= IMAGE MODEL =================
MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    'model',
    'face_model.h5'
)

model = load_model(MODEL_PATH)


# def detect_face(request):
#     """
#     IMAGE DEEPFAKE VIEW
#     """
#     result = None

#     if request.method == "POST" and request.FILES.get("image"):
#         img_file = request.FILES["image"]

#         img = Image.open(img_file).convert("RGB")
#         img = img.resize((64, 64))
#         img = np.array(img).astype("float32") / 255.0
#         img = img.reshape(1, 64, 64, 3)

#         prediction = model.predict(img)
#         predicted_class = np.argmax(prediction)

#         if predicted_class == 0:
#             result = "Real Face Detected"
#         else:
#             result = "Fake Face Detected"

#     return render(request, "upload.html", {"result": result})
# views.py (ONLY IMAGE: Deepfake Real vs Fake)
# -------------------------------------------
# pip install tensorflow opencv-python pillow numpy
#
# Templates:
#   templates/deepfake_upload.html
#   templates/deepfake_result.html
#
import os
import uuid
import cv2
import numpy as np
from PIL import Image

from django.conf import settings
from django.contrib import messages
from django.core.files.storage import FileSystemStorage
from django.shortcuts import render

from tensorflow.keras.models import load_model


# =========================
# IMAGE MODEL PATH (CHANGE)
# =========================
import os
from django.conf import settings

DEEPFAKE_IMAGE_MODEL_PATH = os.path.join(
    settings.BASE_DIR,
    "detector",
    "facemodel.h5"
)

ALLOWED_IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp"}
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15MB


# =========================
# MODEL CACHE
# =========================
_IMG_MODEL = None
def get_image_model():
    global _IMG_MODEL
    if _IMG_MODEL is None:
        if not os.path.exists(DEEPFAKE_IMAGE_MODEL_PATH):
            raise FileNotFoundError(f"Image model not found: {DEEPFAKE_IMAGE_MODEL_PATH}")
        _IMG_MODEL = load_model(DEEPFAKE_IMAGE_MODEL_PATH, compile=False)
        print("✅ Deepfake IMAGE model loaded. input_shape =", _IMG_MODEL.input_shape)
    return _IMG_MODEL


def get_image_hw_from_model(model, fallback=(224, 224)):
    """
    Typical: (None, H, W, 3) or (None, H, W, 1)
    """
    try:
        s = model.input_shape
        if isinstance(s, (list, tuple)) and len(s) >= 4:
            H = s[1] if isinstance(s[1], int) else None
            W = s[2] if isinstance(s[2], int) else None
            if H and W:
                return (H, W)
    except Exception:
        pass
    return fallback


def softmax(x):
    x = x - np.max(x)
    e = np.exp(x)
    return e / (np.sum(e) + 1e-9)


def interpret_real_fake_probs(preds):
    """
    Supports:
      - sigmoid output: (1,1) => fake_prob = preds[0][0]
      - softmax output: (1,2) => assume [REAL, FAKE]
    If your model is [FAKE, REAL], then swap indices below.
    """
    preds = np.array(preds)

    # sigmoid
    if preds.ndim == 2 and preds.shape[1] == 1:
        fake_prob = float(preds[0][0])
        real_prob = 1.0 - fake_prob
        return real_prob, fake_prob

    # softmax (2 classes)
    if preds.ndim == 2 and preds.shape[1] == 2:
        p = preds[0].astype("float32")
        if not np.isclose(np.sum(p), 1.0, atol=1e-3):
            p = softmax(p)
        real_prob = float(p[0])   # assume class0=REAL
        fake_prob = float(p[1])   # assume class1=FAKE
        return real_prob, fake_prob

    # fallback
    mx = float(np.max(preds)) if preds.size else 0.0
    return mx, 1.0 - mx


def risk_level(fake_prob: float):
    if fake_prob >= 0.85:
        return "HIGH"
    if fake_prob >= 0.60:
        return "MEDIUM"
    return "LOW"


ACTIONS_IF_FAKE = [
    "❌ Don’t share/forward this image.",
    "✅ Ask for the ORIGINAL image (not WhatsApp screenshot/compressed) and re-check.",
    "🔁 If used for KYC/login: force a new capture + liveness steps (blink/head turn).",
    "🧑‍💼 Send to admin/manual verification.",
    "🧾 Log this attempt (user + time + IP + file hash) for audit/security.",
]

ACTIONS_IF_REAL = [
    "✅ Allow user to proceed (submit/continue).",
    "🧾 Save the result (label + confidence) for audit history.",
    "💡 If confidence is not high, suggest re-capture in better lighting and re-check.",
]


def predict_image_real_fake(image_path: str):
    model = get_image_model()
    H, W = get_image_hw_from_model(model, fallback=(224, 224))

    img = Image.open(image_path).convert("RGB")
    img_resized = img.resize((W, H))
    arr = np.array(img_resized).astype("float32") / 255.0
    arr = np.expand_dims(arr, axis=0)

    preds = model.predict(arr, verbose=0)
    real_p, fake_p = interpret_real_fake_probs(preds)

    label = "FAKE" if fake_p >= 0.50 else "REAL"
    return label, real_p, fake_p, (H, W)


def deepfake_image_check(request):
    """
    Upload IMAGE -> Predict REAL/FAKE -> Show actions depending on output
    """
    if request.method == "POST" and request.FILES.get("upload"):
        upload = request.FILES["upload"]

        if upload.size and upload.size > MAX_UPLOAD_BYTES:
            messages.error(request, "File too large. Please upload under 15MB.")
            return render(request, "deepfake_upload.html")

        ext = os.path.splitext(upload.name)[1].lower()
        if ext not in ALLOWED_IMAGE_EXT:
            messages.error(request, "Unsupported file type. Upload JPG/PNG/WEBP only.")
            return render(request, "deepfake_upload.html")

        # save
        fss = FileSystemStorage(location=settings.MEDIA_ROOT, base_url=settings.MEDIA_URL)
        safe_name = f"{uuid.uuid4().hex}_{upload.name}"
        filename = fss.save(safe_name, upload)
        file_url = fss.url(filename)
        saved_path = os.path.join(settings.MEDIA_ROOT, filename)

        # optional: create grayscale + binary previews (like your old code)
        try:
            img = Image.open(saved_path).convert("RGB")
            gray = np.array(img.convert("L"))
            gray_name = "gray_" + safe_name
            gray_path = os.path.join(settings.MEDIA_ROOT, gray_name)
            cv2.imwrite(gray_path, gray)
            gray_url = fss.url(gray_name)

            _, binary = cv2.threshold(gray, 160, 255, cv2.THRESH_BINARY)
            bin_name = "binary_" + safe_name
            bin_path = os.path.join(settings.MEDIA_ROOT, bin_name)
            cv2.imwrite(bin_path, binary)
            bin_url = fss.url(bin_name)
        except Exception:
            gray_url = None
            bin_url = None

        try:
            label, real_p, fake_p, (H, W) = predict_image_real_fake(saved_path)
            risk = risk_level(fake_p)

            if label == "FAKE":
                allow_proceed = False
                actions = ACTIONS_IF_FAKE
                messages.error(request, f"⚠️ Fake image detected (fake_prob={fake_p:.2f}).")
            else:
                allow_proceed = True
                actions = ACTIONS_IF_REAL
                messages.success(request, f"✅ Real image detected (real_prob={real_p:.2f}).")

            context = {
                "file_url": file_url,
                "gray_url": gray_url,
                "bin_url": bin_url,

                "raw_label": label,
                "label": "Likely Real" if label == "REAL" else "Suspicious / Fake",

                "real_prob": f"{real_p:.3f}",
                "fake_prob": f"{fake_p:.3f}",
                "risk": risk,
                "model_input_hw": (H, W),

                "allow_proceed": allow_proceed,
                "actions": actions,
            }
            return render(request, "deepfake_result.html", context)

        except Exception as e:
            messages.error(request, f"Prediction error: {e}")
            return render(request, "deepfake_upload.html", {"file_url": file_url})

    return render(request, "deepfake_upload.html")

# ================= VIDEO MODEL =================
def video_upload(request):
    """
    VIDEO DEEPFAKE VIEW
    """
    result = None

    if request.method == "POST" and request.FILES.get("video"):
        video = request.FILES["video"]

        fs = FileSystemStorage(location="media/videos/")
        filename = fs.save(video.name, video)
        video_path = fs.path(filename)

        result = predict_video(video_path)

    return render(request, "video_upload.html", {"result": result})

@login_required
def home(request):
    return render(request, "home.html")

def index(request):
    return render(request, "index.html")

def about(request):
    return render(request, "about.html")

def service(request):
    return render(request, "service.html")

from .forms import ContactForm


def contact_view(request):
    if request.method == "POST":
        form = ContactForm(request.POST)
        if form.is_valid():
            obj = form.save()

            # ✅ Send mail to admin (optional)
            to_email = getattr(settings, "CONTACT_RECEIVER_EMAIL", None)
            try:
                if to_email:
                    subject = f"[DeepShield Contact] {obj.get_topic_display()} • {obj.get_priority_display()}"
                    body = (
                        f"New contact message\n\n"
                        f"Name: {obj.name}\n"
                        f"Email: {obj.email}\n"
                        f"Topic: {obj.get_topic_display()}\n"
                        f"Priority: {obj.get_priority_display()}\n"
                        f"Time: {obj.created_at}\n\n"
                        f"Message:\n{obj.message}\n"
                    )
                    email = EmailMessage(
                        subject=subject,
                        body=body,
                        from_email=getattr(settings, "DEFAULT_FROM_EMAIL", None),
                        to=[to_email],
                        reply_to=[obj.email],  # so admin can reply directly
                    )
                    email.send(fail_silently=True)
            except Exception:
                # email fail shouldn’t break saving
                pass

            messages.success(request, "✅ Message sent successfully! We will contact you soon.")
            return redirect("contact")
        else:
            messages.error(request, "❌ Please correct the form errors below.")
    else:
        form = ContactForm()

    return render(request, "contact.html", {"form": form})

# views.py (UPDATED FAST VIDEO PROCESSING VERSION)
# ✅ Much faster because:
# 1) Processes only FIRST N seconds (default 20s)
# 2) Skips frames to target FPS (default 6 FPS)
# 3) Writes smaller output video (default 0.75 scale)
# 4) Predicts only on processed frames (not every original frame)
# views.py (FAST VIDEO CHECK — NO "Processed (Annotated)" output video)
import os
import uuid
import cv2
import numpy as np

from django.conf import settings
from django.contrib import messages
from django.core.files.storage import FileSystemStorage
from django.shortcuts import render

from tensorflow.keras.models import load_model


# =========================
# CONFIG (CHANGE THIS PATH)
# =========================
#VIDEO_MODEL_PATH = r"D:\Kunal sir project group\25KC06 -  Deep fake Detection\100% code\deepfake detection 100% web updated\deepfake detection 100% web\deepfake detection 100% webs\new d\deepfake_project\detector\fake_event.h5"  # <-- change
import os
from django.conf import settings

VIDEO_MODEL_PATH = os.path.join(
    settings.BASE_DIR,
    "detector",
    "video_model",
    "fake_event.h5"
)
IMG_COLS, IMG_ROWS = 64, 64

ALLOWED_VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
MAX_UPLOAD_BYTES = 120 * 1024 * 1024  # 120MB

# FAST SETTINGS ✅
FAST_MAX_SECONDS = 15       # analyze only first 15 sec
FAST_TARGET_FPS = 5         # analyze ~5 fps
PREDICT_EVERY = 1           # predict every processed frame (2 => faster)


# =========================
# MODEL CACHE
# =========================
_VIDEO_MODEL = None
def get_video_model():
    global _VIDEO_MODEL
    if _VIDEO_MODEL is None:
        if not os.path.exists(VIDEO_MODEL_PATH):
            raise FileNotFoundError(f"Video model not found: {VIDEO_MODEL_PATH}")
        _VIDEO_MODEL = load_model(VIDEO_MODEL_PATH, compile=False)
        print("✅ Deepfake VIDEO model loaded. input_shape =", _VIDEO_MODEL.input_shape)
    return _VIDEO_MODEL


def ensure_media_dirs():
    os.makedirs(settings.MEDIA_ROOT, exist_ok=True)


def predict_frame_label(model, frame_bgr):
    # Same as your Tkinter logic
    img = cv2.resize(frame_bgr, (IMG_COLS, IMG_ROWS), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    X = img.reshape(1, IMG_COLS, IMG_ROWS, 1).astype("float32") / 255.0
    pred = model.predict(X, verbose=0)

    p0 = float(pred[0][0]) if pred.ndim >= 2 else float(pred.flatten()[0])

    # SAME RULE: p0 < 0.5 => FAKE else NORMAL
    is_fake = (p0 < 0.5)
    return ("FAKE" if is_fake else "REAL", p0)


def analyze_video_fast(input_path, max_seconds=FAST_MAX_SECONDS, target_fps=FAST_TARGET_FPS, predict_every=PREDICT_EVERY):
    """
    ✅ FAST analysis:
      - Only first N seconds
      - Skip frames to reach target fps
      - NO output video generation
    """
    model = get_video_model()

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        cap.release()
        raise ValueError("Cannot open uploaded video.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if fps <= 0:
        fps = 25.0

    frame_skip = max(1, int(round(fps / float(target_fps))))
    max_in_frames = int(max_seconds * fps)

    in_frame_index = 0
    processed_frames = 0

    fake_count = 0
    real_count = 0

    last_label = "REAL"
    last_p0 = 0.5

    while True:
        if in_frame_index >= max_in_frames:
            break

        ok, frame = cap.read()
        if not ok:
            break

        in_frame_index += 1
        processed_frames += 1

        if (processed_frames % max(1, int(predict_every))) == 0:
            last_label, last_p0 = predict_frame_label(model, frame)

        if last_label == "FAKE":
            fake_count += 1
        else:
            real_count += 1

        # skip frames quickly
        for _ in range(frame_skip - 1):
            if in_frame_index >= max_in_frames:
                break
            if not cap.grab():
                break
            in_frame_index += 1

    cap.release()

    total = fake_count + real_count
    fake_ratio = (fake_count / total) if total else 0.0
    overall = "FAKE" if fake_ratio >= 0.50 else "REAL"

    return {
        "overall": overall,
        "fake_ratio": float(fake_ratio),
        "fake_count": int(fake_count),
        "real_count": int(real_count),
        "total": int(total),
        "max_seconds": int(max_seconds),
        "frame_skip": int(frame_skip),
        "fps": float(fps),
    }


def deepfake_video_check(request):
    """
    Upload video -> FAST analyze -> show ONLY uploaded video with label (REAL/FAKE)
    """
    if request.method == "POST" and request.FILES.get("upload"):
        upload = request.FILES["upload"]

        if upload.size and upload.size > MAX_UPLOAD_BYTES:
            messages.error(request, "File too large. Please upload under 120MB.")
            return render(request, "deepfake_video_upload.html")

        ext = os.path.splitext(upload.name)[1].lower()
        if ext not in ALLOWED_VIDEO_EXT:
            messages.error(request, "Unsupported file type. Use MP4 / AVI / MOV / MKV / WEBM.")
            return render(request, "deepfake_video_upload.html")

        ensure_media_dirs()

        # save upload
        fss = FileSystemStorage(location=settings.MEDIA_ROOT, base_url=settings.MEDIA_URL)
        vid_id = uuid.uuid4().hex
        saved_name = fss.save(f"{vid_id}{ext}", upload)

        input_path = os.path.join(settings.MEDIA_ROOT, saved_name)
        input_url = fss.url(saved_name)

        try:
            stats = analyze_video_fast(
                input_path=input_path,
                max_seconds=FAST_MAX_SECONDS,
                target_fps=FAST_TARGET_FPS,
                predict_every=PREDICT_EVERY
            )

            fake_ratio = float(stats["fake_ratio"])
            fake_pct = int(round(fake_ratio * 100))
            real_pct = 100 - fake_pct

            overall = stats["overall"]  # REAL / FAKE
            confidence_pct = fake_pct if overall == "FAKE" else real_pct

            if overall == "FAKE":
                messages.error(request, f"⚠️ Fake video detected (fast check, fake_ratio={fake_ratio:.2f}).")
                next_steps = [
                    "❌ Block submission / stop sharing this video.",
                    "✅ Ask to re-record from original camera (avoid screen recordings).",
                    "🧑‍💼 Send to admin/manual review.",
                    "🧾 Log attempt (time/IP/video hash) for audit/security."
                ]
            else:
                messages.success(request, f"✅ Real video detected (fast check, fake_ratio={fake_ratio:.2f}).")
                next_steps = [
                    "✅ Allow user to proceed.",
                    "🧾 Save result (label + confidence) for audit history.",
                    "💡 If quality is low, suggest better lighting + re-record."
                ]

            context = {
                "input_url": input_url,

                "overall": overall,
                "fake_ratio": f"{fake_ratio:.3f}",
                "fake_pct": fake_pct,
                "real_pct": real_pct,
                "confidence_pct": confidence_pct,

                "fake_count": stats["fake_count"],
                "real_count": stats["real_count"],
                "total": stats["total"],

                "max_seconds": stats["max_seconds"],
                "frame_skip": stats["frame_skip"],

                "next_steps": next_steps
            }
            return render(request, "deepfake_video_result.html", context)

        except Exception as e:
            messages.error(request, f"Prediction error: {e}")
            return render(request, "deepfake_video_upload.html", {"input_url": input_url})

    return render(request, "deepfake_video_upload.html")