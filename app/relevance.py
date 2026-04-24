"""
Hybrid relevance engine:
1. Rule-based heuristics handle clear-cut cases instantly (free, fast)
2. Claude handles truly ambiguous cases in batched calls (accurate, within timeout)
3. Results are cached by (current_desc, prior_desc) pair to avoid recomputation
"""

import os
import re
import json
import logging
import hashlib
from typing import List, Dict, Tuple, Optional
import anthropic

logger = logging.getLogger(__name__)

_client = None

def _get_client():
    global _client
    if _client is None:
        key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not key:
            raise ValueError("ANTHROPIC_API_KEY is not set")
        _client = anthropic.Anthropic(api_key=key)
    return _client
# In-memory cache: hash(current_desc, prior_desc) -> bool
_cache: Dict[str, bool] = {}


def _cache_key(current_desc: str, prior_desc: str) -> str:
    raw = f"{current_desc.lower().strip()}||{prior_desc.lower().strip()}"
    return hashlib.md5(raw.encode()).hexdigest()


# Modality regex patterns
MODALITY_PATTERNS = {
    "mri":    r"\bmri\b|\bmr\b|magnetic resonance",
    "ct":     r"\bct\b|\bcta\b|\bcat\b|computed tomography",
    "xray":   r"\bx[\-\s]?ray\b|\bxr\b|\bradiograph|\bpa\b and lat|\bpa and lat\b",
    "us":     r"\bultrasound\b|\bsonograph",
    "pet":    r"\bpet\b|\bpet[/\-]ct\b",
    "mammo":  r"\bmammograph|\bmammo\b|\bmammogram\b",
    "dexa":   r"\bdexa\b|\bdxa\b|\bbone density\b",
    "nm":     r"\bnuclear med|\bscintill|\bspect\b|\bbone scan\b",
}

# Body part regex patterns
BODY_PART_PATTERNS = {
    "brain":     r"\bbrain\b|\bhead\b|\bcranial\b|\bintracranial\b|\bstroke\b|\bneuro\b",
    "spine":     r"\bspine\b|\bspinal\b|\blumbar\b|\bsacral\b|\bc[\-\s]?spine\b|\bt[\-\s]?spine\b|\bl[\-\s]?spine\b",
    "chest":     r"\bchest\b|\bthorax\b|\blung\b|\bpulmonar\b|\bmediastin\b",
    "abdomen":   r"\babdomen\b|\babdominal\b|\bliver\b|\bkidney\b|\bpancrea\b|\bspleen\b|\bgallblad\b",
    "pelvis":    r"\bpelv\b|\bpelvic\b|\bpelvis\b",
    "extremity": r"\barm\b|\bleg\b|\bhand\b|\bfoot\b|\bfeet\b|\bknee\b|\bshoulder\b|\belbow\b|\bwrist\b|\bankle\b|\btibia\b|\bfibula\b|\bfemur\b|\bhumer\b|\bradius\b|\bulna\b|\bhip\b",
    "neck":      r"\bneck\b|\bthyroid\b|\blarynx\b|\btrachea\b",
    "breast":    r"\bbreast\b|\bmamm\b|\bmammogram\b",
    "cardiac":   r"\bcardiac\b|\bheart\b|\bcoronar\b",
    "face":      r"\bface\b|\bfacial\b|\borbital\b|\bsinus\b|\bmandible\b",
}

# Same modality family = compatible
MODALITY_FAMILIES = {
    "mri":   {"mri"},
    "ct":    {"ct"},
    "xray":  {"xray"},
    "us":    {"us"},
    "pet":   {"pet", "nm"},
    "mammo": {"mammo"},
    "dexa":  {"dexa"},
    "nm":    {"nm", "pet"},
}

# Every pair of body parts that are NEVER clinically related
# Both directions listed explicitly
NEVER_RELATED = {
    # brain vs everything below the neck
    ("brain", "chest"),      ("chest", "brain"),
    ("brain", "abdomen"),    ("abdomen", "brain"),
    ("brain", "pelvis"),     ("pelvis", "brain"),
    ("brain", "extremity"),  ("extremity", "brain"),
    ("brain", "breast"),     ("breast", "brain"),
    # chest vs below-chest
    ("chest", "extremity"),  ("extremity", "chest"),
    ("chest", "breast"),     ("breast", "chest"),
    # abdomen vs unrelated
    ("abdomen", "extremity"),("extremity", "abdomen"),
    ("abdomen", "breast"),   ("breast", "abdomen"),
    ("abdomen", "brain"),    ("brain", "abdomen"),
    # pelvis vs unrelated
    ("pelvis", "extremity"), ("extremity", "pelvis"),
    ("pelvis", "breast"),    ("breast", "pelvis"),
    ("pelvis", "brain"),     ("brain", "pelvis"),
    # extremity vs everything non-extremity
    ("extremity", "breast"), ("breast", "extremity"),
    ("extremity", "face"),   ("face", "extremity"),
    ("extremity", "cardiac"),("cardiac", "extremity"),
    ("extremity", "neck"),   ("neck", "extremity"),
    # breast vs unrelated
    ("breast", "spine"),     ("spine", "breast"),
    ("breast", "face"),      ("face", "breast"),
    ("breast", "cardiac"),   ("cardiac", "breast"),
    ("breast", "neck"),      ("neck", "breast"),
    # face vs unrelated
    ("face", "chest"),       ("chest", "face"),
    ("face", "abdomen"),     ("abdomen", "face"),
    ("face", "pelvis"),      ("pelvis", "face"),
    ("face", "spine"),       ("spine", "face"),
    # spine vs unrelated
    ("spine", "chest"),      ("chest", "spine"),
    ("spine", "abdomen"),    ("abdomen", "spine"),
}


def _extract_features(desc: str) -> Tuple[set, set]:
    d = desc.lower()
    modalities = {k for k, pat in MODALITY_PATTERNS.items() if re.search(pat, d)}
    body_parts = {k for k, pat in BODY_PART_PATTERNS.items() if re.search(pat, d)}
    return modalities, body_parts


def _modalities_compatible(m1: set, m2: set) -> Optional[bool]:
    if not m1 or not m2:
        return None
    for mod in m1:
        family = MODALITY_FAMILIES.get(mod, {mod})
        if m2 & family:
            return True
    return False


def _rule_based_decision(current_desc: str, prior_desc: str) -> Optional[bool]:
    """
    Returns True/False when confident, None when Claude should decide.
    Strategy: be aggressive about False only when body parts are clearly unrelated.
    """
    cur_mods, cur_parts = _extract_features(current_desc)
    pri_mods, pri_parts = _extract_features(prior_desc)

    # If any body part pair is in NEVER_RELATED → definitely not relevant
    if cur_parts and pri_parts:
        for cp in cur_parts:
            for pp in pri_parts:
                if (cp, pp) in NEVER_RELATED:
                    return False

    # Same modality AND same body part → clearly relevant
    mod_compat = _modalities_compatible(cur_mods, pri_mods)
    if mod_compat is True and cur_parts and pri_parts and not cur_parts.isdisjoint(pri_parts):
        return True

    # Everything else → Claude decides
    return None


# Claude batch inference

SYSTEM_PROMPT = """You are a radiology workflow assistant. Decide whether each prior radiology exam is relevant for a radiologist reading the current exam for the same patient.

A prior exam IS RELEVANT if:
- Same or closely related body region as the current exam
- Modality provides complementary or comparable diagnostic information
- May show disease progression, prior findings, or baseline useful for the current read

A prior exam is NOT RELEVANT if:
- Completely different body region with no diagnostic relationship to the current exam

Respond ONLY with a valid JSON array. No explanation, no markdown fences.
Format: [{"idx": 0, "relevant": true}, {"idx": 1, "relevant": false}, ...]"""

CLAUDE_CHUNK_SIZE = 150


def _build_claude_prompt(items: List[Dict]) -> str:
    lines = ["Evaluate each prior exam for relevance to the current exam:\n"]
    for item in items:
        lines.append(
            f'[{item["idx"]}] Current: "{item["current_desc"]}" | Prior: "{item["prior_desc"]}"'
        )
    return "\n".join(lines)


def _call_claude_chunk(items: List[Dict]) -> Dict[int, bool]:
    prompt = _build_claude_prompt(items)
    max_tokens = max(512, len(items) * 25 + 256)

    try:
        response = _get_client().messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = response.content[0].text.strip()
        raw = re.sub(r"^```[a-z]*\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw)
        parsed = json.loads(raw)
        result_map = {}
        for entry in parsed:
            idx = entry.get("idx")
            relevant = bool(entry.get("relevant", True))
            if idx is not None:
                result_map[idx] = relevant
        return result_map
    except Exception as e:
        logger.error(f"Claude chunk call failed: {type(e).__name__}: {e}", exc_info=True)
        return {item["idx"]: False for item in items}


def _call_claude(items: List[Dict]) -> Dict[int, bool]:
    if not items:
        return {}

    results: Dict[int, bool] = {}
    for chunk_start in range(0, len(items), CLAUDE_CHUNK_SIZE):
        chunk = items[chunk_start: chunk_start + CLAUDE_CHUNK_SIZE]
        indexed_chunk = [{**item, "idx": i} for i, item in enumerate(chunk)]
        logger.info(
            f"Claude call: items {chunk_start}-{chunk_start + len(chunk) - 1} "
            f"({len(chunk)} pairs)"
        )
        chunk_results = _call_claude_chunk(indexed_chunk)
        for local_idx, relevant in chunk_results.items():
            if local_idx < len(chunk):
                results[chunk[local_idx]["idx"]] = relevant
        # Fill missing with True (safe fallback)
        for item in chunk:
            if item["idx"] not in results:
                logger.error(
                    f"Missing result for idx {item['idx']} "
                    f"(current={item['current_desc']}, prior={item['prior_desc']}), "
                    f"defaulting False (majority-class fallback)"
                )
                results[item["idx"]] = False

    return results


async def predict_relevance_batch(cases) -> List[Dict]:
    predictions = []
    ambiguous = []
    global_idx = 0

    # Pass 1: rule-based
    for case in cases:
        current_desc = case.current_study.study_description
        for prior in case.prior_studies:
            prior_desc = prior.study_description
            cache_k = _cache_key(current_desc, prior_desc)

            if cache_k in _cache:
                result = _cache[cache_k]
            else:
                result = _rule_based_decision(current_desc, prior_desc)

            if result is not None:
                _cache[cache_k] = result
                predictions.append({
                    "global_idx": global_idx,
                    "case_id": case.case_id,
                    "study_id": prior.study_id,
                    "predicted_is_relevant": result,
                })
            else:
                ambiguous.append({
                    "global_idx": global_idx,
                    "idx": len(ambiguous),
                    "case_id": case.case_id,
                    "study_id": prior.study_id,
                    "current_desc": current_desc,
                    "prior_desc": prior_desc,
                    "cache_key": cache_k,
                })
            global_idx += 1

    logger.info(
        f"Rules decided: {len(predictions)} | Sending to Claude: {len(ambiguous)}"
    )

    # Pass 2: deduplicate and send ambiguous to Claude
    seen_pairs: Dict[str, int] = {}
    unique_for_claude = []
    for item in ambiguous:
        ck = item["cache_key"]
        if ck not in seen_pairs and ck not in _cache:
            unique_idx = len(unique_for_claude)
            unique_for_claude.append({
                "idx": unique_idx,
                "orig_key": ck,
                "current_desc": item["current_desc"],
                "prior_desc": item["prior_desc"],
            })
            seen_pairs[ck] = unique_idx

    claude_results = _call_claude(unique_for_claude)

    for item in unique_for_claude:
        result = claude_results.get(item["idx"], True)
        _cache[item["orig_key"]] = bool(result)

    for item in ambiguous:
        result = _cache.get(item["cache_key"], True)
        predictions.append({
            "global_idx": item["global_idx"],
            "case_id": item["case_id"],
            "study_id": item["study_id"],
            "predicted_is_relevant": result,
        })

    # Sort by original order and return
    predictions.sort(key=lambda x: x["global_idx"])
    return [
        {
            "case_id": p["case_id"],
            "study_id": p["study_id"],
            "predicted_is_relevant": p["predicted_is_relevant"],
        }
        for p in predictions
    ]