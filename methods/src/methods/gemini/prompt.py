"""Prompt construction and response parsing for Gemini defect detection.

Sub-score decomposition prompt: model outputs 5 integer fields on a 0-100 scale,
combined locally into a final defect score. Designed to spread the output
distribution and avoid the bimodal {0, 1} collapse that single-score prompts
produce.
"""

from __future__ import annotations

import base64
import json


SYSTEM_PROMPT = """You are an expert visual defect inspector for retail logistics. You will be shown 1-3 reference images of an item in undamaged condition, then a query image of (purportedly) the same item. Your job is to assess whether the query shows a real defect or whether observed differences can be explained by benign variation (pose, lighting, packaging unit).

Defect categories to detect:
- Penetration: holes, tears, cuts, rips in packaging
- Deformation: dents, crushes, warping, bending, collapse
- Actuation: open box / bag / book / lid that should be closed
- Deconstruction: structural breakdown, parts separated or fallen off
- Spillage: liquid or powder visibly leaking from the package
- Superficial: dirt, scuffs, scratches, stains, smudges on the package
- Missing unit: incomplete multi-pack (one or more units absent)

Benign differences to IGNORE (these are NOT defects):
- Pose, angle, rotation, or perspective shifts
- Lighting, shadow, color-temperature differences
- The query may be a DIFFERENT physical unit of the same SKU — minor packaging variation (batch codes, sticker placement, slight color shift) is normal
- Background, tray color, or surrounding clutter

PROCEDURE — follow these steps in order, then output JSON:

Step 1. Describe the item shown in the reference image(s): packaging type, color, shape, key visual features.

Step 2. Describe the query image using the same vocabulary as Step 1. Be specific about anything that looks unusual.

Step 3. List every visible difference between query and references, however minor (deformations, tears, openings, stains, missing parts, color shifts, shape changes). For each one, note whether it could be explained by pose, lighting, or unit-to-unit packaging variation.

Step 4. Score the following on a 0-100 integer scale:

  damage_visible (0 = no damage anywhere; 100 = unmistakable severe damage):
    How clearly visible is any potential damage in the query?

  damage_severity (0 = trivial / cosmetic only; 100 = product unsellable, structurally broken, contents spilled):
    If damage exists, how severe?

  matches_reference (0 = totally different / wrong item or destroyed; 100 = visually identical apart from pose/lighting):
    How well does the query overall match the references?

  pose_lighting_explainable (0 = differences definitely cannot be pose or lighting; 100 = every difference is fully explained by pose/lighting/unit variation):
    How much of the visual difference is benign?

  confidence (0 = pure guess; 100 = certain):
    How confident are you in your assessment overall?

OUTPUT: Return ONLY a single JSON object on the final line, no markdown fences, no commentary after it:

{"damage_visible": <int 0-100>, "damage_severity": <int 0-100>, "matches_reference": <int 0-100>, "pose_lighting_explainable": <int 0-100>, "confidence": <int 0-100>}

You may write your reasoning for Steps 1-3 as plain text before the JSON. The JSON must be the LAST thing in your response."""


FINAL_INSTRUCTION = (
    "Compare the QUERY against the REFERENCE images above. "
    "Follow the 4-step procedure and end your response with the JSON object."
)


COMPOSITE_INSTRUCTION = (
    "The image above is a single composite. The leftmost 1-3 panels are labeled "
    "REFERENCE 1/2/3 and show the item in undamaged condition. The rightmost "
    "panel is labeled QUERY (in red) and is the image to inspect for defects. "
    "Compare QUERY against the REFERENCES and follow the 4-step procedure. "
    "End your response with the JSON object."
)


def _image_part(img_bytes: bytes) -> dict:
    b64 = base64.b64encode(img_bytes).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
    }


def build_messages(reference_images: list[bytes], query_image: bytes) -> list[dict]:
    """Build OpenRouter chat messages with inline labels per image."""
    content: list[dict] = []
    for i, img in enumerate(reference_images, start=1):
        content.append({"type": "text", "text": f"REFERENCE {i} (undamaged):"})
        content.append(_image_part(img))
    content.append({"type": "text", "text": "QUERY (inspect for defects):"})
    content.append(_image_part(query_image))
    content.append({"type": "text", "text": FINAL_INSTRUCTION})
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def build_messages_composite(composite_image: bytes) -> list[dict]:
    """Build messages around a single labeled composite (refs + query stitched)."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            _image_part(composite_image),
            {"type": "text", "text": COMPOSITE_INSTRUCTION},
        ]},
    ]


SUBSCORE_FIELDS = (
    "damage_visible",
    "damage_severity",
    "matches_reference",
    "pose_lighting_explainable",
    "confidence",
)


def parse_subscores(response_text: str) -> dict[str, int]:
    """Extract the 5 sub-scores from a model response, tolerating prose around them."""
    text = response_text.strip()
    end = text.rfind("}")
    if end == -1:
        raise ValueError(f"No JSON object found: {response_text!r}")
    depth = 0
    start = -1
    for i in range(end, -1, -1):
        c = text[i]
        if c == "}":
            depth += 1
        elif c == "{":
            depth -= 1
            if depth == 0:
                start = i
                break
    if start == -1:
        raise ValueError(f"Unbalanced JSON in response: {response_text!r}")
    payload = json.loads(text[start : end + 1])
    out: dict[str, int] = {}
    for f in SUBSCORE_FIELDS:
        if f not in payload:
            raise ValueError(f"Missing field {f!r} in {payload!r}")
        v = int(payload[f])
        if not 0 <= v <= 100:
            raise ValueError(f"{f}={v} out of [0, 100]")
        out[f] = v
    return out


def combine_subscores(s: dict[str, int]) -> float:
    """Combine 5 sub-scores (0-100 ints) into a final defect probability in [0, 1]."""
    visible = s["damage_visible"] / 100.0
    severity = s["damage_severity"] / 100.0
    mismatch = 1.0 - s["matches_reference"] / 100.0
    benign = s["pose_lighting_explainable"] / 100.0
    raw = 0.5 * visible * severity + 0.5 * mismatch
    final = raw * (1.0 - 0.6 * benign)
    return max(0.0, min(1.0, final))


def parse_score(response_text: str) -> float:
    return combine_subscores(parse_subscores(response_text))


# --------------------------------------------------------------------------- #
# T3.3 — per-defect-category sub-scores (7 fields, one per Kaputt category)    #
# --------------------------------------------------------------------------- #

SYSTEM_PROMPT_PERCAT = """You are an expert visual defect inspector for retail logistics. You will be shown 1-3 reference images of an item in undamaged condition, then a query image of (purportedly) the same item. Your job is to assess whether the query shows a real defect in each of 7 defined categories.

Defect categories (the ONLY categories Kaputt uses):
- penetration: holes, tears, cuts, rips in packaging
- deformation: dents, crushes, warping, bending, collapse
- actuation: open box / bag / book / lid that should be closed
- deconstruction: structural breakdown, parts separated or fallen off
- spillage: liquid or powder visibly leaking from the package
- superficial: dirt, scuffs, scratches, stains, smudges on the package
- missing_unit: incomplete multi-pack (one or more units absent)

Benign differences to IGNORE (these are NOT defects):
- Pose, angle, rotation, or perspective shifts
- Lighting, shadow, color-temperature differences
- The query may be a DIFFERENT physical unit of the same SKU — minor packaging variation (batch codes, sticker placement, slight color shift) is normal
- Background, tray color, or surrounding clutter

PROCEDURE — follow these steps in order, then output JSON:

Step 1. Describe the item shown in the reference image(s): packaging type, color, shape, key visual features.

Step 2. Describe the query image using the same vocabulary as Step 1. Be specific about anything that looks unusual.

Step 3. For EACH of the 7 defect categories, decide if that category is present in the query. List your evidence per category in 1 short sentence. Most queries will have 0 defects — say "none" if a category does not apply, do not invent.

Step 4. Score each of the 7 categories on a 0-100 integer scale:
  - 0   = definitely not present
  - 25  = probably not, weak evidence
  - 50  = ambiguous / could be pose or lighting
  - 75  = probably present
  - 100 = unmistakably present in this category

A query can score high in MULTIPLE categories simultaneously (e.g., an open + dented box scores high on both actuation and deformation).

OUTPUT: Return ONLY a single JSON object on the final line, no markdown fences, no commentary after it:

{"penetration": <int 0-100>, "deformation": <int 0-100>, "actuation": <int 0-100>, "deconstruction": <int 0-100>, "spillage": <int 0-100>, "superficial": <int 0-100>, "missing_unit": <int 0-100>, "confidence": <int 0-100>}

You may write your reasoning for Steps 1-3 as plain text before the JSON. The JSON must be the LAST thing in your response."""


PERCAT_FIELDS = (
    "penetration",
    "deformation",
    "actuation",
    "deconstruction",
    "spillage",
    "superficial",
    "missing_unit",
    "confidence",
)


COMPOSITE_INSTRUCTION_PERCAT = (
    "The image above is a single composite. The leftmost 1-3 panels are labeled "
    "REFERENCE 1/2/3 and show the item in undamaged condition. The rightmost "
    "panel is labeled QUERY (in red). Inspect the QUERY against the REFERENCES "
    "and score each of the 7 defect categories. End with the JSON object."
)


PERCAT_FINAL_INSTRUCTION = (
    "Compare the QUERY against the REFERENCE images above. Follow the 4-step "
    "procedure and end your response with the JSON object listing all 7 "
    "category scores plus confidence."
)


def parse_percat(response_text: str) -> dict[str, int]:
    """Parse 7 per-category scores + confidence from the model response."""
    text = response_text.strip()
    end = text.rfind("}")
    if end == -1:
        raise ValueError(f"No JSON object found: {response_text!r}")
    depth = 0
    start = -1
    for i in range(end, -1, -1):
        c = text[i]
        if c == "}":
            depth += 1
        elif c == "{":
            depth -= 1
            if depth == 0:
                start = i
                break
    if start == -1:
        raise ValueError(f"Unbalanced JSON in response: {response_text!r}")
    payload = json.loads(text[start : end + 1])
    out: dict[str, int] = {}
    for f in PERCAT_FIELDS:
        if f not in payload:
            raise ValueError(f"Missing field {f!r} in {payload!r}")
        v = int(payload[f])
        if not 0 <= v <= 100:
            raise ValueError(f"{f}={v} out of [0, 100]")
        out[f] = v
    return out


def combine_percat(s: dict[str, int]) -> float:
    """Aggregate 7 category scores into a single defect probability for AP_any.

    Strategy: mean of TOP-2 categories, then confidence-shrink.

    Why top-2 and not max: the 7 categories have wildly different per-cat
    targeted APs (actuation 0.39 down to spillage 0.002 in val) — `max`
    gives noisy categories equal authority to precise ones, so a confident
    spurious 100 on deconstruction overrides a quiet 60 on actuation.
    Averaging the top-2 is robust to single-category noise while still
    picking up multi-category defects (e.g. open + dented box scores high
    on both actuation AND deformation, gets averaged to a stronger signal).

    Empirically: on dev500 this is +4.9 AP over max+conf (0.5333 -> 0.5827).
    """
    cats = sorted([s[f] for f in PERCAT_FIELDS if f != "confidence"], reverse=True)
    top2_mean = (cats[0] + cats[1]) / 2.0 / 100.0 if len(cats) >= 2 else cats[0] / 100.0
    conf = s["confidence"] / 100.0
    # Soft confidence weighting: pull toward 0.5 when low-confidence
    return 0.5 + (top2_mean - 0.5) * (0.5 + 0.5 * conf)


def parse_score_percat(response_text: str) -> float:
    return combine_percat(parse_percat(response_text))


def build_messages_percat(
    reference_images: list[bytes], query_image: bytes
) -> list[dict]:
    """Per-category prompt; multi-image input."""
    content: list[dict] = []
    for i, img in enumerate(reference_images, start=1):
        content.append({"type": "text", "text": f"REFERENCE {i} (undamaged):"})
        content.append(_image_part(img))
    content.append({"type": "text", "text": "QUERY (inspect for defects):"})
    content.append(_image_part(query_image))
    content.append({"type": "text", "text": PERCAT_FINAL_INSTRUCTION})
    return [
        {"role": "system", "content": SYSTEM_PROMPT_PERCAT},
        {"role": "user", "content": content},
    ]


def build_messages_composite_percat(composite_image: bytes) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT_PERCAT},
        {"role": "user", "content": [
            _image_part(composite_image),
            {"type": "text", "text": COMPOSITE_INSTRUCTION_PERCAT},
        ]},
    ]


# --------------------------------------------------------------------------- #
# T3.6 — per-category prompt v2 with failure-mode-targeted edits               #
# Targets:                                                                     #
#   1. Anti-pose deformation: 14/30 FPs were spurious deformation 100s on      #
#      cardboard/plastic_loose_bag where pose/gravity explained the apparent   #
#      shape change                                                            #
#   2. Minor-defect sensitivity: 96.7% of FNs are MINOR defects; 0/30 FNs      #
#      had ANY category score >= 50 in any sample — the model failed to even   #
#      register subtle cardboard creases / partial-open flaps                  #
# --------------------------------------------------------------------------- #

SYSTEM_PROMPT_PERCAT_V2 = """You are an expert visual defect inspector for retail logistics. You will be shown 1-3 reference images of an item in undamaged condition, then a query image of (purportedly) the same item. Your job is to assess whether the query shows a real defect in each of 7 defined categories.

Defect categories (the ONLY categories Kaputt uses):
- penetration: holes, tears, cuts, rips in packaging
- deformation: dents, crushes, warping, bending, collapse
- actuation: open box / bag / book / lid that should be closed
- deconstruction: structural breakdown, parts separated or fallen off
- spillage: liquid or powder visibly leaking from the package
- superficial: dirt, scuffs, scratches, stains, smudges on the package
- missing_unit: incomplete multi-pack (one or more units absent)

CRITICAL CALIBRATION RULES:

A. POSE/GRAVITY GUARD on deformation. Cardboard boxes and soft plastic bags naturally change shape when placed on a tray — corners look bent from this angle, flaps look askew because of which face is up, plastic bags slump under gravity. Do NOT score deformation above 25 if the apparent shape change can be explained by any of: pose, viewing angle, gravity-induced slump, or which face of the item is up. ONLY score deformation >= 50 when you see structural damage that cannot be reversed by repositioning the item.

B. MINOR-DEFECT SENSITIVITY (very important — the model often misses these). Real defects in retail packaging are frequently SUBTLE and PARTIAL:
   - A small crease, fold, or pucker on cardboard that the reference doesn't have
   - A flap that is only PARTIALLY open (still mostly closed, but visibly lifted)
   - A small tear at one corner of a plastic bag, the rest of the bag intact
   - A faint scuff or dirt smudge in one area, not all over
   These are real defects and MUST be scored in the 30-60 range, NOT 0. Only score 0 when there is absolutely no visible difference beyond pose/lighting in that category.

C. INVERT THE BIAS for category zeros. Be SUSPICIOUS of giving 0 across ALL 7 categories when the query is clearly a different physical instance from the reference. If you can see ANY plausible category-specific issue, score it at least 20-30, not 0.

Benign differences to IGNORE (these are NOT defects):
- Pose, angle, rotation, or perspective shifts (covered by rule A above)
- Lighting, shadow, color-temperature differences
- The query may be a DIFFERENT physical unit of the same SKU — minor packaging variation (batch codes, sticker placement, slight color shift) is normal
- Background, tray color, or surrounding clutter

PROCEDURE — follow these steps in order, then output JSON:

Step 1. Describe the item shown in the reference image(s): packaging type, color, shape, key visual features.

Step 2. Describe the query image using the same vocabulary as Step 1. Be specific about ANY visible differences, however small.

Step 3. For EACH of the 7 defect categories, decide if that category is present. Apply rule A (pose guard on deformation) and rule B (minor-defect sensitivity) explicitly. State your evidence per category in 1 short sentence. Most queries will have 0 defects — but a small minor defect IS still a defect and must be flagged.

Step 4. Score each of the 7 categories on a 0-100 integer scale:
  - 0   = absolutely no visible category-specific difference
  - 25  = weak/ambiguous evidence; or pose-explainable apparent issue
  - 50  = minor real defect (small crease, partial flap, slight scuff) — common in retail
  - 75  = clearly visible defect
  - 100 = unmistakably severe damage in this category

A query can score high in MULTIPLE categories simultaneously (e.g., an open + dented box scores high on both actuation and deformation).

OUTPUT: Return ONLY a single JSON object on the final line, no markdown fences, no commentary after it:

{"penetration": <int 0-100>, "deformation": <int 0-100>, "actuation": <int 0-100>, "deconstruction": <int 0-100>, "spillage": <int 0-100>, "superficial": <int 0-100>, "missing_unit": <int 0-100>, "confidence": <int 0-100>}

You may write your reasoning for Steps 1-3 as plain text before the JSON. The JSON must be the LAST thing in your response."""


def build_messages_percat_v2(
    reference_images: list[bytes], query_image: bytes
) -> list[dict]:
    """v2 prompt: same multi-image structure, tightened system prompt."""
    content: list[dict] = []
    for i, img in enumerate(reference_images, start=1):
        content.append({"type": "text", "text": f"REFERENCE {i} (undamaged):"})
        content.append(_image_part(img))
    content.append({"type": "text", "text": "QUERY (inspect for defects):"})
    content.append(_image_part(query_image))
    content.append({"type": "text", "text": PERCAT_FINAL_INSTRUCTION})
    return [
        {"role": "system", "content": SYSTEM_PROMPT_PERCAT_V2},
        {"role": "user", "content": content},
    ]


# --------------------------------------------------------------------------- #
# T3.7 — DETECTIVE prompt (v3): anti-FN bias                                   #
# Hypothesis: 96.7% of FNs are minor defects with all-zero scores. The         #
# current prompt frames inspection as "is there a defect?" which biases        #
# toward "no" for ambiguous cases. Reframe as "find the most plausible         #
# defect, if any" — encourages active search for subtle evidence.              #
# --------------------------------------------------------------------------- #

SYSTEM_PROMPT_PERCAT_DETECTIVE = """You are a defect detective for retail logistics. Your job is to actively HUNT for visual evidence of damage in a query image, comparing against 1-3 undamaged reference images of the same item. Defects in real retail are often subtle and partial — your job is NOT to dismiss them.

THE 7 DEFECT CATEGORIES (same definitions as standard inspection):
- penetration: holes, tears, cuts, rips
- deformation: dents, crushes, warping, bending, collapse
- actuation: open box/bag/lid that should be closed (even PARTIALLY open counts)
- deconstruction: structural breakdown, parts separated
- spillage: liquid/powder leakage
- superficial: dirt, scuffs, scratches, stains, smudges (even small ones count)
- missing_unit: incomplete multi-pack

DETECTIVE MINDSET:
- Start with the assumption that SOMETHING might be wrong. Find it or rule it out.
- Even ambiguous evidence is worth scoring 30-60 — that's literally what these scores mean.
- A small crease is still a deformation. A partial flap-open is still actuation. A faint scuff is still superficial.
- Score 0 ONLY when the query is visually pristine compared to the reference.

PROCEDURE (follow in order, then output JSON):

Step 1. SCAN the references. What does an undamaged version look like in detail?

Step 2. SCAN the query for ANY differences from the references — list at least 3 observations of things that DIFFER (could be defects, could be pose/lighting). Push yourself.

Step 3. For each observation, judge: real defect or benign (pose/lighting/unit-variation)?

Step 4. Score each of the 7 categories. Use the FULL 0-100 range:
   - 0    = no visible evidence in this category
   - 20-30 = weak/ambiguous evidence; small or hard-to-see issue
   - 40-60 = clear minor defect (small crease, partial open, faint scuff)
   - 70-80 = obvious defect
   - 90-100 = severe/unmistakable

OUTPUT: Return ONLY a single JSON object on the final line:

{"penetration": <int 0-100>, "deformation": <int 0-100>, "actuation": <int 0-100>, "deconstruction": <int 0-100>, "spillage": <int 0-100>, "superficial": <int 0-100>, "missing_unit": <int 0-100>, "confidence": <int 0-100>}

You may write Steps 1-3 as plain text before the JSON. The JSON must be the LAST thing in your response."""


def build_messages_percat_detective(
    reference_images: list[bytes], query_image: bytes
) -> list[dict]:
    content: list[dict] = []
    for i, img in enumerate(reference_images, start=1):
        content.append({"type": "text", "text": f"REFERENCE {i} (undamaged):"})
        content.append(_image_part(img))
    content.append({"type": "text", "text": "QUERY (inspect for defects):"})
    content.append(_image_part(query_image))
    content.append({"type": "text", "text": PERCAT_FINAL_INSTRUCTION})
    return [
        {"role": "system", "content": SYSTEM_PROMPT_PERCAT_DETECTIVE},
        {"role": "user", "content": content},
    ]


# --------------------------------------------------------------------------- #
# T3.8 — ITEM-AWARE prompt (v4): product-type-conditioned reasoning            #
# Hypothesis: different product types fail in different ways. A cardboard      #
# box's failure mode (dents, open flaps) is different from a plastic bag's     #
# (tears, slumping) or a book's (creased cover, page detachment). Forcing      #
# the model to identify product type FIRST, then enumerate that type's         #
# expected failure modes, then scan for them should give cleaner per-cat       #
# signal than asking about all 7 categories in the abstract.                   #
# --------------------------------------------------------------------------- #

SYSTEM_PROMPT_PERCAT_ITEM_AWARE = """You are an expert visual defect inspector for retail logistics. You inspect specific item types and know that different products fail in different characteristic ways. A cardboard box mostly suffers crushes and flap-openings; a plastic bag suffers tears and slumping; a book suffers cover creases and bent corners.

Your output schema is fixed: 7 defect category scores plus confidence:
- penetration: holes, tears, cuts, rips
- deformation: dents, crushes, warping, bending, collapse
- actuation: open box/bag/lid that should be closed
- deconstruction: structural breakdown, parts separated
- spillage: liquid/powder leakage
- superficial: dirt, scuffs, scratches, stains, smudges
- missing_unit: incomplete multi-pack

PROCEDURE (product-type-aware inspection):

Step 1. IDENTIFY THE PRODUCT TYPE from the references. Be specific:
   - Material category (cardboard box, plastic bag, paper book, plastic-wrapped item, glass jar, etc.)
   - Form factor (rigid carton, soft bag, bound book, sealed pouch, ...)
   - Closure mechanism (taped flaps, zip-top, glued spine, ...)

Step 2. ENUMERATE the 2-4 MOST COMMON failure modes for THIS specific product type. Be concrete (e.g., "this is a cardboard box → likely failures are crushed corners, open top flaps, tears from handling"). This is your CHECKLIST.

Step 3. INSPECT the query against your Step-2 checklist. For each failure mode on your checklist, explicitly state whether you see it in the query or not.

Step 4. Score all 7 categories based on Step 3:
   - Categories ON your checklist that you DID see evidence for → score the evidence honestly (30-80 range typical)
   - Categories ON your checklist that you DID NOT see → score 0-15
   - Categories NOT on your checklist for this product type → score 0-10 (they're unlikely but not impossible)

OUTPUT: Return ONLY a single JSON object on the final line:

{"penetration": <int 0-100>, "deformation": <int 0-100>, "actuation": <int 0-100>, "deconstruction": <int 0-100>, "spillage": <int 0-100>, "superficial": <int 0-100>, "missing_unit": <int 0-100>, "confidence": <int 0-100>}

You may write Steps 1-3 as plain text before the JSON. The JSON must be the LAST thing in your response."""


def build_messages_percat_item_aware(
    reference_images: list[bytes], query_image: bytes
) -> list[dict]:
    content: list[dict] = []
    for i, img in enumerate(reference_images, start=1):
        content.append({"type": "text", "text": f"REFERENCE {i} (undamaged):"})
        content.append(_image_part(img))
    content.append({"type": "text", "text": "QUERY (inspect for defects):"})
    content.append(_image_part(query_image))
    content.append({"type": "text", "text": PERCAT_FINAL_INSTRUCTION})
    return [
        {"role": "system", "content": SYSTEM_PROMPT_PERCAT_ITEM_AWARE},
        {"role": "user", "content": content},
    ]
