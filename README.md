
PriorIQ — smart prior exam relevance

# Relevant Priors API

Predicts whether prior radiology exams are relevant to a current examination.

## Architecture

Hybrid rule-based + Claude LLM approach:
1. Regex-based modality & body part extraction handles clear-cut cases instantly
2. Claude (claude-sonnet-4) handles ambiguous cases in a single batched call
3. In-memory cache prevents duplicate LLM calls

## Quick Start (Local)

```bash
# Install dependencies
pip install -r requirements.txt

# Set your API key
export ANTHROPIC_API_KEY=sk-ant-...

# Run the server
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# Test with the sample request
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "cases": [{
      "case_id": "1001016",
      "patient_id": "606707",
      "current_study": {
        "study_id": "3100042",
        "study_description": "MRI BRAIN STROKE LIMITED WITHOUT CONTRAST",
        "study_date": "2026-03-08"
      },
      "prior_studies": [
        {"study_id": "2453245", "study_description": "MRI BRAIN STROKE LIMITED WITHOUT CONTRAST", "study_date": "2020-03-08"},
        {"study_id": "992654", "study_description": "CT HEAD WITHOUT CNTRST", "study_date": "2021-03-08"},
        {"study_id": "111111", "study_description": "X-RAY CHEST PA AND LATERAL", "study_date": "2019-01-01"}
      ]
    }]
  }'
```

## Local Evaluation

```bash
# Run against public eval JSON (download from challenge page)
python tests/evaluate_local.py --data public_eval.json

# Run against live endpoint
python tests/evaluate_local.py --data public_eval.json --url https://your-app.railway.app/predict

# Limit to first 10 cases for quick check
python tests/evaluate_local.py --data public_eval.json --cases 10
```

## Run Unit Tests

```bash
python tests/test_rules.py
```

## Deploy to Railway (Recommended — Free)

1. Install Railway CLI: `npm install -g @railway/cli`
2. Login: `railway login`
3. Create project: `railway init`
4. Set env var: `railway variables set ANTHROPIC_API_KEY=sk-ant-...`
5. Deploy: `railway up`
6. Get URL: `railway open`

## Deploy to Render (Alternative — Free)

1. Push code to GitHub
2. Go to render.com → New Web Service → connect repo
3. Add environment variable: `ANTHROPIC_API_KEY=sk-ant-...`
4. Deploy (uses `render.yaml` config automatically)

## API

### POST /predict

Request:
```json
{
  "cases": [{
    "case_id": "string",
    "patient_id": "string",
    "current_study": {"study_id": "string", "study_description": "string", "study_date": "string"},
    "prior_studies": [{"study_id": "string", "study_description": "string", "study_date": "string"}]
  }]
}
```

Response:
```json
{
  "predictions": [
    {"case_id": "string", "study_id": "string", "predicted_is_relevant": true}
  ]
}
```

### GET /health → `{"status": "healthy"}`
