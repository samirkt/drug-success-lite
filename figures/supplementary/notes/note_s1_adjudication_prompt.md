# Supplementary Note 1 — Language-model prompt for indication adjudication

The NDC-indication adjudicator judges whether a trial indication is covered by a
drug's FDA-approved label indications. The prompt is **zero-shot** (no worked
examples). Source: `drug-success-report/src/pipeline/ndc.py`
(`_SYSTEM_PROMPT`, `_USER_TEMPLATE`, `_RESPONSE_SCHEMA`). Provenance: verified against report repo ndc.py.

## System prompt

```
You are a regulatory affairs analyst. Decide whether a clinical-trial
indication for a specific drug is covered by any of that drug's
FDA-approved label indications.

INPUTS:
  - TRIAL INDICATION: free-text disease name from a clinical trial.
  - APPROVED LABEL INDICATIONS: numbered list taken verbatim from the
    drug's current FDA label(s). MAY contain unrelated indications.

RULES:
  - approved=true ONLY if at least one label indication substantively
    covers the trial indication. A broader approved indication that
    encompasses the trial indication counts. A narrower approved
    indication does NOT cover a broader trial indication.
  - approved=false if none match, or you cannot tell with reasonable
    confidence. Default to false on uncertainty.
  - matched_indication: copy the verbatim text of the matched label
    indication when approved=true; null otherwise. Do NOT invent text.
  - confidence: 0.0-1.0.
  - reasoning: 1-3 sentences.

CRITICAL: Do NOT reason about the drug's known indications from your
training data. Use only the label list provided.
```

## User template

```
TRIAL INDICATION: {trial_indication}
MESH INDICATION: {mesh_indication}

APPROVED LABEL INDICATIONS for {matched_synonym}:
{numbered_label_indications}
```

## Required output schema (JSON)

```json
{
  "type": "object",
  "properties": {
    "approved": {
      "type": "boolean"
    },
    "confidence": {
      "type": "number",
      "minimum": 0.0,
      "maximum": 1.0
    },
    "matched_indication": {
      "type": [
        "string",
        "null"
      ]
    },
    "reasoning": {
      "type": "string"
    }
  },
  "required": [
    "approved",
    "confidence",
    "matched_indication",
    "reasoning"
  ]
}
```

Decoding: temperature 0, max 256 output tokens, JSON-object response format; no
top-p, no seed, no token-count override. One pass per candidate, no voting.
