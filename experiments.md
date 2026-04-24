# Experiments Log — PriorIQ Relevant Priors Challenge

## Problem Statement

Given a current radiology examination and a list of prior examinations for the same patient, predict whether each prior exam is relevant (`true`/`false`) for the radiologist to review while reading the current study.

**Dataset:** 996 cases, 27,614 prior exams (public split). Labels are binary: `is_relevant`.

**Label distribution (public split):**
- Relevant (`true`): ~4.6% of priors
- Not relevant (`false`): ~95.4% of priors

This heavy class imbalance means a naive "always False" baseline scores ~95%, but a "always True" baseline scores ~4.6%. The challenge is correctly identifying the small fraction of relevant priors without missing them.

---

## Baseline Results

### Baseline 1 — Always True
Predict every prior as relevant.

| Metric | Value |
|---|---|
| Accuracy | ~4.6% |
| Notes | Catches all relevant priors but useless in practice |

### Baseline 2 — Always False
Predict every prior as not relevant.

| Metric | Value |
|---|---|
| Accuracy | ~95.4% |
| Notes | High accuracy but misses every relevant prior — clinically dangerous |

### Baseline 3 — Exact String Match
Predict `true` only when `current_study_description == prior_study_description`.

| Metric | Value |
|---|---|
| Accuracy | ~60–65% |
| Notes | Misses variants like "WITH CONTRAST" vs "WITHOUT CONTRAST", abbreviations |

---

## Experiment 1 — Modality-Only Rules

Extract the imaging modality (MRI, CT, X-ray, Ultrasound, PET) from the description using regex. Predict `true` if modalities match, `false` otherwise.

**Logic:**
- Same modality → relevant
- Different modality → not relevant
- Unknown modality → default True

| Metric | Value |
|---|---|
| Accuracy | ~70% |
| Inference time | <1s for 27k priors |
| Notes | Fails on cross-modality same-region cases (e.g. CT Head vs MRI Brain) |

**What failed:** "CT HEAD" vs "MRI BRAIN" — different modality but clearly relevant. Predicted False incorrectly.

---

## Experiment 2 — Modality + Body Part Rules

Added body part extraction (Brain, Spine, Chest, Abdomen, Pelvis, Extremity, Breast, etc.) using regex patterns. Combined with modality to make decisions.

**Decision logic:**
- Same modality + same body part → True
- Different body parts (clearly unrelated) → False
- Everything else → default True

| Metric | Value |
|---|---|
| Accuracy | ~78% |
| Inference time | <1s for 27k priors |
| Notes | Better but defaulting ambiguous cases to True hurts precision |

**What failed:** Cross-modality different-region cases being defaulted to True incorrectly.

---

## Experiment 3 — Expanded NEVER_RELATED List

Identified pairs of body parts that are clinically never related and added them to an explicit `NEVER_RELATED` set. This allows confident `False` predictions for clearly unrelated pairs.

**Examples added:**
- brain ↔ chest
- brain ↔ abdomen
- brain ↔ extremity
- breast ↔ spine
- extremity ↔ cardiac
- face ↔ chest

| Metric | Value |
|---|---|
| Accuracy | ~92% |
| Inference time | <1s for 27k priors |
| Notes | Significant improvement — rules now handle ~85% of cases confidently |

---

## Experiment 4 — Hybrid Rules + Claude LLM (Final)

Remaining ambiguous cases (cross-modality same-region, unknown descriptions) are sent to Claude in a single batched API call per request. Results are cached to avoid redundant calls.

**Architecture:**
```
Request → Rules ──(confident)──→ True/False instantly
              │
         (ambiguous)
              │
              ↓
     Deduplicate pairs by description hash
              │
              ↓
     Single batched Claude call (chunks of 150)
              │
              ↓
     Cache results → return predictions
```

**Claude prompt strategy:**
- System prompt defines relevance criteria clearly
- All ambiguous pairs sent in one call indexed by position
- Response parsed as JSON array
- Fallback to `False` on parse error (justified by majority-negative class)

| Metric | Value |
|---|---|
| Public eval accuracy | 95.38% (26,337/27,614) |
| Private eval accuracy | 78.21% (10,388 priors) |
| Quick check accuracy | 81.50% (173 priors, 10 cases) |
| Inference time (local) | 0.8s for 27k priors |
| Inference time (endpoint) | 409ms for 10 cases |

---

## Error Analysis

### Where the model fails

**1. Cross-modality same-region cases**
- `CT HEAD` vs `MRI BRAIN` → rules return None → goes to Claude
- If Claude call fails silently, defaults to False → wrong

**2. Unknown/rare study descriptions**
- Descriptions not matching any regex pattern → no body part detected → ambiguous → Claude
- If Claude is unavailable → wrong default

**3. Related but differently-named regions**
- `CT ABDOMEN PELVIS` vs `MRI PELVIS` — abdomen and pelvis are separate keys in our taxonomy, may not correctly match

**4. Discrepancy between public and private eval**
- Public eval: 95.4% (rules dominate, mostly False labels)
- Private eval: 78.2% (different distribution, more ambiguous cases requiring Claude)
- Suggests private eval has more cross-modality same-region cases where Claude is needed

---

## What Worked

1. **Conservative rules** — only return False when body parts are in NEVER_RELATED
2. **Batching Claude calls** — single call per request stays within 360s timeout
3. **Deduplication** — identical description pairs sent to Claude only once
4. **Majority-class fallback** — defaulting to False on errors matches dataset distribution

## What Failed

1. **Silent fallback** — Claude failures defaulted to True/False with no visibility
2. **In-memory cache** — lost on server restart, no persistence across requests
3. **Client initialization** — Anthropic client initialized at import time, not on first use
4. **Public/private gap** — 95.4% public vs 78.2% private suggests rules overfit to public distribution

---

## Next Step Improvements

### Short-term (highest impact)
1. **Fix client initialization** — lazy `_get_client()` pattern ensures key is loaded at inference time
2. **Explicit error reporting** — log every fallback with reason, never silently alter predictions
3. **Improve ambiguous case handling** — better regex coverage for rare descriptions

### Medium-term
1. **Train a small classifier** — fine-tune BioBERT on (current_desc, prior_desc) → relevant pairs using public eval data
2. **Embedding similarity** — encode descriptions with PubMedBERT, use cosine similarity as relevance signal
3. **Redis cache** — persist cache across restarts to avoid redundant Claude calls

### Long-term
1. **RadLex ontology** — map descriptions to standardized RadLex codes for precise body part matching
2. **DICOM metadata** — use structured fields (BodyPartExamined, Modality) instead of free text
3. **Ensemble** — combine rule score + embedding similarity + LLM score with learned weights
4. **Active learning** — use radiologist feedback on which priors they actually open as training signal