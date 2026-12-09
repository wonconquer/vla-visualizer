# Deploy on Streamlit Community Cloud

Use the public repository `wonconquer/vla-visualizer`, branch `main`, and the
root file `app.py`. In Advanced settings select Python 3.12. In the app's
Sharing settings, keep **This app is public and searchable**. Public repositories
use public visibility by default. The initial app launch needs no Streamlit
secrets. [Community Cloud deployment](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
and [sharing settings](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app).

## Reproduce locally

Use Python 3.12 on Linux x86-64. A clean checkout uses the same CPU requirements
as Community Cloud. The existing local CUDA lock remains available in
`requirements.lock.txt`.

```bash
python3.12 -m venv .venv-cloud
source .venv-cloud/bin/activate
python -m pip install -r requirements.txt
python -m pip check
streamlit run app.py
```

Streamlit will provide its own app URL. The bundled lessons, model architecture,
recorded instruction comparison and captured inference do not require any model
download, lab path, SSH session, or dataset cache. In **Beginner**, use **Open recorded 10-iteration
loop** to inspect measured feature maps. Hover or focus previews a token; click
or Enter pins the measurement.

Explicit SO100 inference, training and experiment jobs can download the pinned
public model files into a local runtime cache on first use. Jobs retain their
existing time, storage and concurrency limits. Use `VLA_DOWNLOAD_MODELS=0` for
cache-only operation. The recorded views remain usable if a model download or job
fails. Share no private session receipts. Runtime files may be lost on restart.

The root `packages.txt` supplies FFmpeg, Graphviz and the Linux rendering
libraries. LIBERO also needs its separate simulator Python dependencies,
official task assets, compatible checkpoint and a working headless renderer.
See [simulation setup and staged verification](SIMULATION_AND_NAVIGATION.md).
The Simulation page reports actual readiness for the worker interpreter.
Deployment startup and model or simulator performance must be verified
separately on the issued Community Cloud URL.

The lab's recorded CPU runs sampled about 3 GiB of peak process-group memory
for checkpoint inference and about 4.9 GiB for two-step training. These
measurements used the existing lab PyTorch build. They establish no memory
requirement or successful run on Community Cloud. If a public job stops,
check the app and worker logs for its first failure.
