# Deployment

The dashboard is a Streamlit app (`dashboard/app.py`).

## Run locally

```bash
pip install -r requirements.txt
streamlit run dashboard/app.py
```

The app opens at http://localhost:8501.

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Create a new app pointing at this repository, branch `main`, main file `dashboard/app.py`.
4. Streamlit installs `requirements.txt` and serves the app at a public URL.

Trained model artifacts in `models/` are loaded at startup, so no training runs on the server.
