# Face Search (DeepFace + ArcFace)

This is the face recognition module I built for my missing-persons reunification project, Punaha Milana. The idea is simple: upload a photo, and the system compares it against a database of known faces and tells you who it matches (with a confidence score), instead of just returning a flat "yes/no."

I built this piece separately first to get the face-matching logic right before wiring it into the bigger app, so it works as a standalone demo too.

## How it works

The app uses [DeepFace](https://github.com/serengil/deepface) with the ArcFace model to convert each face into a 512-dimensional embedding vector. When you upload a query image, it:

1. Extracts an embedding from the uploaded face
2. Compares it (cosine similarity) against pre-computed embeddings of every identity in `db_images/`
3. Returns the top 3 closest matches with a confidence score

For identities with multiple reference photos, I average their embeddings together instead of comparing against each photo individually — this made matches noticeably more stable, since a single photo can have bad lighting or a weird angle that throws off the comparison.

Embeddings are computed once and cached in memory, so the app doesn't recompute the whole database on every search. The first search after starting the app takes a bit longer (it's building the cache) — there's a live progress stream (Server-Sent Events) that shows this happening in the UI instead of just leaving you staring at a spinner.

## About the sample data

`db_images/` contains 150 images (50 people, 3 photos each) sampled from **LFW — Labeled Faces in the Wild**, a public dataset commonly used for face recognition research. These are not real Punaha Milana users — they're just here so the demo has something to search against out of the box. In the actual application, this folder is replaced with real case photos uploaded by police/family/NGO users.

## Tech used

- Flask
- DeepFace (ArcFace model)
- NumPy
- Server-Sent Events for live progress updates on the frontend

## Running it

```bash
pip install -r requirements.txt
python app.py
```

Then open `http://127.0.0.1:5000`, upload a photo, and it'll search against everything in `db_images/`.

First run will be slow since it has to embed all 150 images — after that they're cached in memory for the rest of the session.

## Notes / things I'd improve

- Right now the cache is in-memory only, so it rebuilds every time the server restarts. Persisting it (pickle or a small vector DB) would make restarts instant.
- The similarity threshold (`SIMILARITY_THRESHOLD = 0.25`) was tuned by testing against this specific sample set — it'll probably need re-tuning for a different / larger database.
- Detection backend is currently OpenCV (fast, decent accuracy). Might swap to a more accurate detector like RetinaFace if speed isn't a bottleneck once this is deployed.