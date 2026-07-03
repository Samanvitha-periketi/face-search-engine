import os
import base64
import tempfile
import json
import queue
import threading
from collections import defaultdict
from flask import Flask, request, jsonify, render_template, Response, stream_with_context
from deepface import DeepFace
import numpy as np

app = Flask(__name__)

# Always resolves relative to this file — not the shell's working directory
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "db_images")

SIMILARITY_THRESHOLD = 0.25
SIM_FLOOR = 0.20
SIM_CEIL  = 0.55

_embeddings_cache = None
_cache_lock = threading.Lock()

# ── SSE broadcast ──────────────────────────────────────────────────────────────
_status_subscribers = []
_status_lock = threading.Lock()


def broadcast(msg_type: str, **kwargs):
    payload = json.dumps({"type": msg_type, **kwargs})
    with _status_lock:
        dead = []
        for q in _status_subscribers:
            try:
                q.put_nowait(payload)
            except queue.Full:
                dead.append(q)
        for q in dead:
            _status_subscribers.remove(q)


# ── Name helper ────────────────────────────────────────────────────────────────
def extract_person_name(filename: str) -> str:
    stem  = os.path.splitext(filename)[0]
    parts = stem.lower().split("_")
    while parts and (parts[-1].isdigit() or parts[-1] == "db"):
        parts.pop()
    return " ".join(parts).title() if parts else stem.title()


# ── Embedding cache ────────────────────────────────────────────────────────────
def get_db_embeddings():
    global _embeddings_cache
    with _cache_lock:
        if _embeddings_cache is not None:
            return _embeddings_cache

        if not os.path.isdir(DB_PATH):
            print(f"ERROR: db_images folder not found at {DB_PATH}")
            broadcast("cache_error", message=f"db_images folder not found at {DB_PATH}")
            _embeddings_cache = []
            return []

        broadcast("cache_start", message="Building face database cache…")

        files = [
            f for f in os.listdir(DB_PATH)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        total = len(files)
        print(f"Found {total} images in {DB_PATH}")
        broadcast("cache_progress", done=0, total=total,
                  message=f"Found {total} images — starting embedding…")

        grouped = defaultdict(lambda: {"embeddings": [], "path": None})

        for i, fname in enumerate(files, 1):
            fpath = os.path.join(DB_PATH, fname)
            name  = extract_person_name(fname)

            try:
                result = DeepFace.represent(
                    img_path=fpath,
                    model_name="ArcFace",
                    enforce_detection=True,
                    detector_backend="opencv"
                )
                if result:
                    grouped[name]["embeddings"].append(np.array(result[0]["embedding"]))
                    if grouped[name]["path"] is None:
                        grouped[name]["path"] = fpath

            except Exception as e:
                print(f"Skipping {fname}: {e}")

            if i % 5 == 0 or i == total:
                broadcast("cache_progress", done=i, total=total,
                          message=f"Embedded {i} / {total} images…")

        cache = []
        for name, data in grouped.items():
            if not data["embeddings"]:
                continue
            avg_vec = np.mean(data["embeddings"], axis=0)
            cache.append({
                "name":      name,
                "embedding": avg_vec,
                "path":      data["path"],
                "n_images":  len(data["embeddings"]),
            })

        _embeddings_cache = cache
        broadcast("cache_done",
                  message=f"Cache ready — {len(cache)} identities loaded.",
                  total=len(cache))
        print(f"Cache ready: {len(cache)} identities")
        return cache


def cosine_similarity(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


def sim_to_confidence(sim: float) -> float:
    scaled = (sim - SIM_FLOOR) / (SIM_CEIL - SIM_FLOOR)
    return round(min(max(scaled, 0.0), 1.0) * 100, 1)


def find_top_matches(query_path: str, top_n: int = 3):
    broadcast("search_start", message="Extracting face embedding from query image…")
    db = get_db_embeddings()

    query_result = DeepFace.represent(
        img_path=query_path,
        model_name="ArcFace",
        enforce_detection=False,
        detector_backend="opencv"
    )

    if not query_result:
        broadcast("search_error", message="No face detected in uploaded image.")
        return []

    query_vec = np.array(query_result[0]["embedding"])
    broadcast("search_progress", message=f"Comparing against {len(db)} identities…")

    scores = []
    for entry in db:
        sim = cosine_similarity(query_vec, entry["embedding"])
        if sim < SIMILARITY_THRESHOLD:
            continue
        scores.append({
            "name":       entry["name"],
            "path":       entry["path"],
            "cosine_sim": sim,
            "confidence": sim_to_confidence(sim),
            "n_images":   entry["n_images"],
        })

    scores.sort(key=lambda x: x["cosine_sim"], reverse=True)
    top = scores[:top_n]
    broadcast("search_done", message=f"Found {len(top)} match(es).")
    return top


def encode_image_to_base64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/cache_status")
def cache_status():
    """Polling endpoint — lets the frontend check cache state on page load."""
    return jsonify({
        "ready": _embeddings_cache is not None,
        "count": len(_embeddings_cache) if _embeddings_cache else 0
    })


@app.route("/status")
def status_stream():
    q = queue.Queue(maxsize=50)
    with _status_lock:
        _status_subscribers.append(q)

    # If cache is already done when a new client connects, tell them immediately
    if _embeddings_cache is not None:
        q.put_nowait(json.dumps({
            "type": "cache_done",
            "message": f"Cache ready — {len(_embeddings_cache)} identities loaded.",
            "total": len(_embeddings_cache)
        }))

    def generate():
        yield 'data: {"type":"connected"}\n\n'
        try:
            while True:
                try:
                    msg = q.get(timeout=25)
                    yield f"data: {msg}\n\n"
                except queue.Empty:
                    yield ": heartbeat\n\n"
        except GeneratorExit:
            pass
        finally:
            with _status_lock:
                if q in _status_subscribers:
                    _status_subscribers.remove(q)

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/search", methods=["POST"])
def search():
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    img_file = request.files["image"]
    if img_file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    suffix = os.path.splitext(img_file.filename)[-1] or ".jpg"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        img_file.save(tmp.name)
        tmp_path = tmp.name

    try:
        matches = find_top_matches(tmp_path, top_n=3)

        results = []
        for m in matches:
            img_b64 = encode_image_to_base64(m["path"])
            results.append({
                "name":       m["name"],
                "confidence": m["confidence"],
                "image":      f"data:image/jpeg;base64,{img_b64}",
                "n_images":   m["n_images"],
            })

        return jsonify({"results": results})

    except Exception as e:
        broadcast("search_error", message=str(e))
        return jsonify({"error": str(e)}), 500

    finally:
        os.unlink(tmp_path)

if __name__ == "__main__":
    threading.Thread(target=get_db_embeddings, daemon=True).start()
    app.run(debug=False, port=5000, threaded=True)