import multiprocessing
import os
import sys

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import uvicorn

if __name__ == "__main__":
    multiprocessing.freeze_support()
    if getattr(sys, "frozen", False):
        bundle_dir = getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
        if bundle_dir not in sys.path:
            sys.path.insert(0, bundle_dir)
    from config import APP_SUPPORT_DIR, ensure_app_dirs

    ensure_app_dirs()
    os.chdir(str(APP_SUPPORT_DIR))
    from main import app

    port = int(os.environ.get("VOXFORGE_PORT", "18421"))
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")
