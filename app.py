# app.py — SBERT + lazy load + tek worker ile düşük bellek
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pickle, os

app = Flask(__name__)
CORS(app)

# --- Global referanslar (lazy load için None) ---
st_model = None
model_attending = None
model_interpreting = None
model_shaping = None
embedding_model_name = None

# (Opsiyonel) Torch thread sayısını sınırla
try:
    import torch
    torch.set_num_threads(1)
except Exception:
    pass

def load_all():
    """İlk istek geldiğinde modelleri ve SBERT'i yükle."""
    global st_model, model_attending, model_interpreting, model_shaping, embedding_model_name
    if st_model is not None:
        return  # zaten yüklendi

    # 1) Embedding model adını oku
    try:
        with open("embedding_model_name.txt", "r") as f:
            embedding_model_name = f.read().strip()
    except FileNotFoundError:
        # Varsayılan olarak küçük model kullanmak istersen burada değiştir
        embedding_model_name = "all-MiniLM-L6-v2"

    # 2) SBERT'i yükle (lazy)
    from sentence_transformers import SentenceTransformer
    st_model = SentenceTransformer(embedding_model_name)

    # 3) Sınıflandırıcıları yükle
    with open("model_attending.pkl", "rb") as f:
        model_attending = pickle.load(f)
    with open("model_interpreting.pkl", "rb") as f:
        model_interpreting = pickle.load(f)
    with open("model_shaping.pkl", "rb") as f:
        model_shaping = pickle.load(f)

@app.route("/chat", methods=["POST"])
def chat():
    load_all()  # ilk istek geldiğinde yükler
    data = request.get_json(silent=True) or {}
    message = (data.get("message") or "").strip()
    if not message:
        return jsonify({"reply": "❌ Lütfen bir mesaj girin."}), 400

    # Basit temizleme (eğitimle tutarlı)
    import re, string
    def clean_text(t):
        t = t.lower()
        t = t.translate(str.maketrans('', '', string.punctuation))
        t = re.sub(r"\s+", " ", t).strip()
        return t

    text_clean = clean_text(message)

    # SBERT embedding
    X = st_model.encode([text_clean])

    # AŞAMA MANTIĞI (senin mevcut akışın)
    # Not: Burada aşama durumunu basitleştirdim; senin stage_status sözlüğünü kullanmak istersen ekle.
    # Örnek: attending -> interpreting -> shaping
    # Burada sadece sınıf sonuçlarını döndürelim:
    att = bool(model_attending.predict(X)[0])
    itp = bool(model_interpreting.predict(X)[0])
    shp = bool(model_shaping.predict(X)[0])

    # Basit, teşvik edici geri bildirim örneği:
    if not att:
        reply = "🧠 Attending için: Öğrencinin ne yaptığını/hangi stratejiyi kullandığını açıkça **betimleyin**."
    elif not itp:
        reply = "🔍 Interpreting için: Öğrencinin ifadesinden **ne anladığınızı** çıkarım cümlesiyle netleştirin."
    elif not shp:
        reply = "📣 Shaping için: Öğrenciyi ileri taşıyacak **kısa bir yönlendirme** veya soru ekleyin."
    else:
        reply = "🎉 Tüm aşamalar olumlu görünüyor; güzel ilerliyorsunuz!"

    return jsonify({
        "reply": reply,
        "predictions": {
            "attending": att,
            "interpreting": itp,
            "shaping": shp
        }
    })

@app.route("/")
def home():
    return send_from_directory(".", "index.html")

@app.route("/healthz")
def healthz():
    return {"ok": True}, 200

if __name__ == "__main__":
    load_all()  # Modeli ve pkl dosyalarını baştan yükle
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
