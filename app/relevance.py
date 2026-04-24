"""
Hybrid relevance engine:
1. Rule-based heuristics handle clear-cut cases instantly (free, fast)
2. Claude handles ambiguous cases in batched calls (accurate, within timeout)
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

# ── Anthropic client ──────────────────────────────────────────────────────────
_client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", ""))

# ── In-memory cache: (norm_current, norm_prior) -> bool ──────────────────────
_cache: Dict[str, bool] = {}


def _cache_key(current_desc: str, prior_desc: str) -> str:
    raw = f"{current_desc.lower().strip()}||{prior_desc.lower().strip()}"
    return hashlib.md5(raw.encode()).hexdigest()


# ── Radiology taxonomy helpers ─────────────────────────────────────────────────

MODALITY_PATTERNS = {
    "mri":      r"\bmri\b|\bmr\b|magnetic resonance",
    "ct":       r"\bct\b|\bcta\b|\bcat\b|computed tomography",
    "xray":     r"\bx[\-\s]?ray\b|\bxr\b|\bradiograph|\bchest\b pa|\bpa\b and lat",
    "us":       r"\bultrasound\b|\bus\b|\becho\b|\bsonograph",
    "pet":      r"\bpet\b|\bpet[/\-]ct\b|\bnuclear\b",
    "fluoro":   r"\bfluoroscopy\b|\bfluoro\b|\bbarium\b|\bswallow\b",
    "mammo":    r"\bmammograph|\bmammo\b",
    "dexa":     r"\bdexa\b|\bdxa\b|\bbone density\b",
    "angio":    r"\bangiograph|\bangio\b",
    "nm":       r"\bnuclear med|\bscintill|\bspect\b|\bbone scan\b",
}

BODY_PART_PATTERNS = {
    "brain":    r"\bbrain\b|\bhead\b|\bcranial\b|\bintracranial\b|\bstroke\b|\bneuro\b",
    "spine":    r"\bspine\b|\bspinal\b|\bcervical\b|\bthoracic\b|\blumbar\b|\bsacral\b|\bc[\-\s]?spine\b|\bt[\-\s]?spine\b|\bl[\-\s]?spine\b",
    "chest":    r"\bchest\b|\bthorax\b|\bthoracic\b|\blung\b|\bpulmonar\b|\bcardiac\b|\bheart\b|\bmediastin\b",
    "abdomen":  r"\babdomen\b|\babdominal\b|\bpelv\b|\bpelvic\b|\bliver\b|\bkidney\b|\bpancrea\b|\bspleen\b|\bgallblad\b|\baorta\b",
    "extremity":r"\barm\b|\bleg\b|\bhand\b|\bfoot\b|\bfeet\b|\bknee\b|\bshoulder\b|\belbow\b|\bwrist\b|\bankle\b|\bhip\b|\btibia\b|\bfibula\b|\bfemur\b|\bhumer\b|\bradius\b|\bulna\b",
    "neck":     r"\bneck\b|\bcervical\b|\bthyroid\b|\blarynx\b|\btrachea\b",
    "breast":   r"\bbreast\b|\bmamm\b",
    "face":     r"\bface\b|\bfacial\b|\borbital\b|\bsinus\b|\bmandible\b|\btemporal\b",
    "cardiac":  r"\bcardiac\b|\bheart\b|\bcoronar\b|\becho\b",
    "vascular": r"\bvascular\b|\baorta\b|\barteries\b|\bveins\b|\bdoppler\b",
}

# Modalities considered "same family" for relevance
MODALITY_FAMILIES = {
    "mri":  {"mri"},
    "ct":   {"ct"},
    "xray": {"xray"},
    "us":   {"us"},
    "pet":  {"pet"},
    "fluoro":{"fluoro"},
    "mammo":{"mammo"},
    "dexa": {"dexa"},
    "angio":{"angio", "ct", "mri"},
    "nm":   {"nm", "pet"},
}


def _extract_features(desc: str) -> Tuple[set, set]:
    """Return (modalities, body_parts) detected in a description."""
    d = desc.lower()
    modalities = {k for k, pat in MODALITY_PATTERNS.items() if re.search(pat, d)}
    body_parts = {k for k, pat in BODY_PART_PATTERNS.items() if re.search(pat, d)}
    return modalities, body_parts


def _modalities_compatible(m1: set, m2: set) -> Optional[bool]:
    """
    Returns True if compatible, False if clearly incompatible, None if uncertain.
    """
    if not m1 or not m2:
        return None  # Can't determine → send to Claude
    for mod in m1:
        family = MODALITY_FAMILIES.get(mod, {mod})
        if m2 & family:
            return True
    return False


def _rule_based_decision(current_desc: str, prior_desc: str) -> Optional[bool]:
    """
    Fast heuristic. Returns True/False if confident, None if Claude should decide.
    """
    cur_mods, cur_parts = _extract_features(current_desc)
    pri_mods, pri_parts = _extract_features(prior_desc)

    mod_compat = _modalities_compatible(cur_mods, pri_mods)

    # Body parts clearly disjoint (and we know both) → not relevant regardless of modality
    if cur_parts and pri_parts and cur_parts.isdisjoint(pri_parts):
        # Exception: some grouped regions share clinical context
        overlapping_groups = [
            {"abdomen", "chest"},
            {"cardiac", "chest"},
            {"neck", "brain"},
            {"face", "brain"},
        ]
        grouped = any(
            (cur_parts & g) and (pri_parts & g) for g in overlapping_groups
        )
        if not grouped:
            return False

    # Same modality family AND same (or compatible) body part → clearly relevant
    if mod_compat is True and cur_parts and pri_parts and not cur_parts.isdisjoint(pri_parts):
        return True

    # Different modalities but same/overlapping body part → ambiguous (let Claude decide)
    # e.g. CT Chest vs X-ray Chest, MRI Brain vs CT Head
    if mod_compat is False and cur_parts and pri_parts and not cur_parts.isdisjoint(pri_parts):
        return None  # Claude will likely say True (cross-modality same region = relevant)

    # Modalities clearly incompatible AND body parts different/unknown → not relevant
    if mod_compat is False and (not cur_parts or not pri_parts or cur_parts.isdisjoint(pri_parts)):
        return False

    return None  # Ambiguous → use Claude


# ── Claude batch inference ─────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a radiology workflow assistant. Your job is to decide whether a prior radiology examination is relevant for a radiologist to review when reading a new (current) examination for the same patient.

A prior exam is RELEVANT if:
- It examines the same or closely related body region as the current exam
- It uses a modality that provides complementary or comparable information
- It may show disease progression, prior findings, or baseline comparison useful for the current read

A prior exam is NOT RELEVANT if:
- It covers a completely different body region
- It has no diagnostic relationship to the current exam

You will receive a JSON array of cases. For each case, return a JSON array of predictions.
Respond ONLY with a valid JSON array, no explanation, no markdown.

Format:
[
  {"idx": 0, "relevant": true},
  {"idx": 1, "relevant": false},
  ...
]
"""


def _build_claude_prompt(items: List[Dict]) -> str:
    """items: list of {idx, current_desc, prior_desc}"""
    lines = ["Evaluate each prior exam for relevance to the current exam:\n"]
    for item in items:
        lines.append(
            f'[{item["idx"]}] Current: "{item["current_desc"]}" | Prior: "{item["prior_desc"]}"'
        )
    return "\n".join(lines)


CLAUDE_CHUNK_SIZE = 200  # max pairs per Claude call to stay within token limits


def _call_claude_chunk(items: List[Dict]) -> Dict[int, bool]:
    """
    Call Claude for one chunk of ambiguous items.
    items: list of {idx, current_desc, prior_desc}  (idx is 0-based within this chunk)
    Returns {idx: bool} keyed by the idx values in items.
    """
    prompt = _build_claude_prompt(items)
    # Each output line is ~30 tokens; leave headroom for long desc names
    max_tokens = max(512, len(items) * 20 + 256)

    try:
        response = _client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = response.content[0].text.strip()
        raw = re.sub(r"^```[a-z]*\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw)
        parsed = json.loads(raw)
        # Key by idx field from Claude's response; fall back to position
        result_map = {}
        for entry in parsed:
            idx = entry.get("idx")
            relevant = bool(entry.get("relevant", True))
            if idx is not None:
                result_map[idx] = relevant
        return result_map
    except Exception as e:
        logger.error(f"Claude chunk call failed: {e}")
        return {item["idx"]: True for item in items}  # safe fallback


def _call_claude(items: List[Dict]) -> Dict[int, bool]:
    """
    Call Claude for all ambiguous items, chunking into batches of CLAUDE_CHUNK_SIZE
    to keep token counts manageable. Returns {orig_idx: bool}.
    """
    if not items:
        return {}

    results: Dict[int, bool] = {}
    for chunk_start in range(0, len(items), CLAUDE_CHUNK_SIZE):
        chunk = items[chunk_start: chunk_start + CLAUDE_CHUNK_SIZE]
        # Re-index within the chunk so Claude sees 0-based indices
        indexed_chunk = [
            {**item, "idx": i} for i, item in enumerate(chunk)
        ]
        logger.info(
            f"Claude call: items {chunk_start}–{chunk_start + len(chunk) - 1} "
            f"({len(chunk)} pairs)"
        )
        chunk_results = _call_claude_chunk(indexed_chunk)
        # Map chunk-local indices back to original global indices
        for local_idx, relevant in chunk_results.items():
            orig_item = chunk[local_idx] if local_idx < len(chunk) else None
            if orig_item is not None:
                results[orig_item["idx"]] = relevant
            else:
                logger.warning(f"Claude returned out-of-range idx {local_idx}")
        # Fill any missing with True (safe fallback)
        for item in chunk:
            if item["idx"] not in results:
                logger.warning(f"No result for idx {item['idx']}, defaulting True")
                results[item["idx"]] = True

    return results


# ── Public entrypoint ──────────────────────────────────────────────────────────

async def predict_relevance_batch(cases) -> List[Dict]:
    """
    Process all cases. Uses rules first, batches ambiguous cases to Claude.
    Returns list of prediction dicts.
    """
    predictions = []
    ambiguous = []  # items needing Claude: {global_idx, case_id, study_id, current_desc, prior_desc}
    global_idx = 0

    # ── Pass 1: rule-based ────────────────────────────────────────────────────
    for case in cases:
        current_desc = case.current_study.study_description
        for prior in case.prior_studies:
            prior_desc = prior.study_description
            cache_k = _cache_key(current_desc, prior_desc)

            if cache_k in _cache:
                result = _cache[cache_k]
                logger.debug(f"Cache hit: {current_desc} | {prior_desc} → {result}")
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
        f"Rule-based: {len(predictions)} decided | Ambiguous: {len(ambiguous)} → Claude"
    )

    # ── Pass 2: Claude for ambiguous ──────────────────────────────────────────
    # Batch all ambiguous items into ONE Claude call (avoids timeout)
    # But deduplicate by (current_desc, prior_desc) first
    seen_pairs: Dict[str, bool] = {}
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
            seen_pairs[ck] = unique_idx  # track which idx this key maps to

    claude_results = _call_claude(unique_for_claude)

    # Map results back to cache by orig_key (not positional index)
    for item in unique_for_claude:
        result = claude_results.get(item["idx"], True)
        _cache[item["orig_key"]] = bool(result)

    # Now resolve all ambiguous predictions
    for item in ambiguous:
        result = _cache.get(item["cache_key"], True)
        predictions.append({
            "global_idx": item["global_idx"],
            "case_id": item["case_id"],
            "study_id": item["study_id"],
            "predicted_is_relevant": result,
        })

    # ── Sort by original order and return ─────────────────────────────────────
    predictions.sort(key=lambda x: x["global_idx"])
    return [
        {
            "case_id": p["case_id"],
            "study_id": p["study_id"],
            "predicted_is_relevant": p["predicted_is_relevant"],
        }
        for p in predictions
    ]
