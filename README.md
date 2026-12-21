# MovieIQ Streamlit App

## Files
- `MovieIQ.py` — Streamlit dashboard and prediction app
- `requirements.txt` — Python dependencies
- `movies.csv` — your project dataset (must be placed beside `MovieIQ.py`)

## Run locally
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

 python -m pip install -r requirements.txt
 python -m streamlit run MovieIQ.py

```

Open the local URL printed by Streamlit (usually http://localhost:8501).

## Deploy to Streamlit Community Cloud
1. Push `MovieIQ.py`, `requirements.txt`, and `movies.csv` to a GitHub repository.
2. In Streamlit Community Cloud, create an app from that repository.
3. Set the main file path to `MovieIQ.py`.
4. Deploy. The dataset must be committed to the repository or loaded from a supported external source.

## Notes
- The app expects the seven project columns: budget, revenue, popularity, runtime, vote_average, title, genres.
- The target is `revenue > budget`.
- Revenue is excluded from model input to avoid target leakage.
- The model trains from the dataset at app startup.
