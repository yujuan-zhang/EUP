import os
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor

# Off-main-thread plotting: the macOS GUI backend crashes in worker threads.
os.environ.setdefault("MPLBACKEND", "Agg")

from flask import Flask, render_template
from transformers import AutoTokenizer, AutoModelForMaskedLM

from blueprints.upload import bp as upload_bp
from blueprints.shap_upload import bp as shap_bp

current_dir = os.path.dirname(os.path.realpath(__file__))

app = Flask(__name__)


def _load_secret_key():
    """SECRET_KEY from env, else a random key persisted next to the app."""
    if os.environ.get("EUP_SECRET_KEY"):
        return os.environ["EUP_SECRET_KEY"]
    key_file = os.path.join(current_dir, ".secret_key")
    if not os.path.exists(key_file):
        with open(key_file, "w") as f:
            f.write(secrets.token_hex(32))
        os.chmod(key_file, 0o600)
    with open(key_file) as f:
        return f.read().strip()


app.config["SECRET_KEY"] = _load_secret_key()
app.config["PROCESSING_STATUS"] = {}
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # hard cap on request bodies

# Per-job output directory (not the macOS $TMPDIR, which gets purged).
app.config["JOB_DIR"] = os.environ.get("EUP_JOB_DIR", os.path.join(current_dir, "data", "jobs"))
os.makedirs(app.config["JOB_DIR"], exist_ok=True)
JOB_RETENTION_SECONDS = 7 * 24 * 3600

# Inference device for ESM2: auto (mps > cuda > cpu), mps, cuda or cpu.
app.config["EUP_DEVICE"] = os.environ.get("EUP_DEVICE", "auto")

# Model, weights and hyper-parameter paths
model_dir = os.path.join(current_dir, "model", "ESM2_3B", "esm2_t36_3B_UR50D")
app.model_weights = os.path.join(current_dir, "model", "vae_resdnn_model.pth")
app.model_shap_path = os.path.join(current_dir, "model", "CVAE_checkpoint_epoch_12.pth")
app.params = os.path.join(current_dir, "model", "VAE_100_ResDNNModel_best_hyperparameters.xlsx")

# ESM2-3B (~11 GB) is loaded once per process; run exactly one server process.
app.tokenizer = AutoTokenizer.from_pretrained(model_dir)
app.model = AutoModelForMaskedLM.from_pretrained(model_dir, output_hidden_states=True)
app.model.eval()

# One job at a time: jobs wait in this queue instead of running concurrently
# (each one needs the shared 11 GB model and saturates the CPU/GPU).
app.job_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="eup-job")


def _cleanup_old_jobs():
    while True:
        cutoff = time.time() - JOB_RETENTION_SECONDS
        job_dir = app.config["JOB_DIR"]
        for name in os.listdir(job_dir):
            path = os.path.join(job_dir, name)
            try:
                if os.path.isfile(path) and os.path.getmtime(path) < cutoff:
                    os.remove(path)
            except OSError:
                pass
        time.sleep(3600)


threading.Thread(target=_cleanup_old_jobs, daemon=True, name="eup-cleanup").start()

app.register_blueprint(upload_bp)
app.register_blueprint(shap_bp)


@app.route("/", methods=["GET", "POST"])
def home():
    return render_template("affiliates.html")


@app.route("/Instruction", methods=["GET", "POST"])
def Instruction():
    return render_template("Instruction.html")


@app.route("/Contact", methods=["GET", "POST"])
def Contact():
    return render_template("contact.html")


@app.route("/healthz")
def healthz():
    return "ok"


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("EUP_PORT", 5000)))
