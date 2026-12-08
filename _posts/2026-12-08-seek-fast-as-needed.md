---
layout: post
title: "Seek Fast as Needed"
subtitle: "A sub-second System-1 model that seeks out calibrated verification questions when something needs asking, and abstains when it doesn't."
description: "System1Seeker: a sub-second System-1 model that inspects traces, payloads, and proposed actions to ask calibrated verification questions or abstain in ~105 ms."
date: 2026-12-08
author: Tanisha Banik
---

While reading through some of my agent execution traces, I kept noticing a pattern.

An OpenTelemetry trace could have many spans and finish with `status: OK` and a confident final answer even though halfway through, a tool had silently returned an empty payload, four upstream retries had failed or the agent had skipped a failing test instead of fixing the bug. On the flip side, plenty of long traces were completely healthy with nothing wrong at all.

And while using a standard reasoning LLM to inspect those traces or check risky actions before execution, two things got in the way:

1. **Latency:** Waiting 6 to 15 seconds of Chain-of-Thought tokens just to find out *what question needs to be verified* is too slow when you need to check a risky action in real time or scan thousands of traces at scale.
2. **Over-eager nitpicking:** LLMs are trained to always say *something*. Give them a completely clean run and they still invent vague, low-value questions rather than staying quiet.

That made me think spotting that something doesn't add up like *"Wait, why is that field blank?"*, *"Did anyone approve deleting those rows?"*, *"Isn't that medication unsafe at this blood pressure?"* is rarely slow. It is an immediate **System-1 reflex**: notice the gap, frame a short, relevant, answerable question and know how sure you are before interrupting someone given you have the domain knowledge.

**System1Seeker** is an open-weight 9B model trained specifically for that reflex. Give it any raw structured or unstructured input (`dict`, JSON, YAML, code, logs, multi-span traces) and a one-line intent and in roughly **0.70 seconds** it either:
- Returns a small set of **typed, verifiable questions** (yes/no boolean checks, bounded multiple-choice options, or ordinal rubrics), each paired with a **calibrated trustworthiness score** and an **epistemic uncertainty estimate**, or
- Returns an empty list (`"questions": []`) in **~0.10 seconds** when nothing needs to be asked.

## The Idea Behind It

Normally, fast System-1 models only score fixed labels you write ahead of time, so how do you get a System-1 model to *generate* questions you don't know yet? [Jeveration](https://arxiv.org/abs/2611.24738) showed that System-1 models can actually generate structured outputs in parallel, as long as those parallel outputs share a small coordinating state so they don't drift or repeat each other.

Once you skip Chain-of-Thought to generate fast, though, a second problem shows up: studies on [System-1 vs. System-2 compute](https://arxiv.org/abs/2501.02497) and [reasoning on a spectrum](https://arxiv.org/abs/2503.15848) show that stripping out step-by-step reasoning makes models much faster, **but also makes them overconfident**. So how do you make a sub-second model less overconfident without calling a slow LLM judge? [Kadavath et al.](https://arxiv.org/abs/2207.05221) and [Guo et al.](https://arxiv.org/abs/1706.04599) point to the answer: even when a model's surface text sounds sure of itself, its internal hidden layers carry a clear signal of whether a statement is actually grounded in the input and that signal can be calibrated into honest probabilities.

Following that thread led me directly to System1Seeker.

## How System1Seeker Works

System1Seeker takes two inputs:
- **`state`:** the context or data you want inspected (an execution trace, JSON payload, code snippet and so on).
- **`intent`:** a one-line instruction telling the model *what angle to inspect from* (for example, *"Check whether this database action needs human approval"* vs. *"Audit this trace for silent tool failures"* steering what counts as worth asking on the exact same data).

Without generating a Chain-of-Thought scratchpad or calling an external LLM judge, System1Seeker evaluates the pair in sub-second time, either abstaining when no question is needed or returning a non-overlapping set of typed questions (`yes/no`, `choice` or `score`). Every returned question comes with a **calibrated confidence score** and an **uncertainty estimate**, automatically filtering out ungrounded or low-signal drafts before they reach you.

## Performance

Tested across **1,952 held-out candidate questions** (at the default `0.50` confidence threshold), **32 unseen multi-domain cases**, a **31.5k-token multi-span trace** and **live HTTP traffic on 1x H100 GPU** (`vLLM` + FastAPI):

### 1. Calibration & Premise Filtering (`1,952` Held-Out Candidates)

Confidence scores are only useful inline if they match empirical accuracy and filter out broken premises:

| Metric | Result | What It Shows |
| :--- | :--- | :--- |
| **Overall AUROC** | `0.984` | Separates grounded, high-value questions from flawed drafts |
| **Calibration (ECE / Brier)** | `0.013` / `0.041` | Predicted confidence closely tracks empirical accuracy |
| **Uncertainty Ratio (`uncertainty_std`)** | `3.55x` (`0.093` vs. `0.026`) | Flawed drafts carry 3.5x higher epistemic uncertainty |
| **Valid Question Recall (`0.50` cutoff)** | `82.0%` | Grounded questions retained at the default precision threshold |
| **Invalid / Redundant Draft Rejection** | `100.0%` | Rejects already-answered, off-intent, duplicate and wrong-type drafts |
| **Subtle Premise Error Rejection** | `91.8%` / `84.1%` | Rejects swapped entities/statuses (`91.8%`) and altered numbers (`84.1%`) |

### 2. Real-World Inputs & Long Traces

- **Across 32 new cases outside training** (agent traces, SQL tool calls, clinical notes, invoices, ML code and server configs): it **never repeated a question (`0` duplicates)** and **stayed quiet (`questions: []`)** when nothing was wrong.
- **On a `31.5k`-token trace** with 2 real bugs buried inside thousands of normal spans: it **caught both real bugs (`2/2`)** with **`0` false alarms** on the healthy parts.

### 3. Live H100 Serving Speed (`POST /v1/questions`)

| Path / Stage | Latency |
| :--- | :--- |
| **Clean-input abstention (`questions: []`)** | `~90–105 ms` |
| **Question generation + calibration (`p50`)** | `601.6 ms` + `77.3 ms` |
| **Full HTTP round-trip (`p50` / `p95`)** | `703.5 ms` / `912.4 ms` |

## Examples in Code

### 1. Auditing an OpenTelemetry Span Trace
```python
res = seeker.generate_questions(
    state={
        "trace_id": "4bf92f3577b34da6a3ce929d0e0e4736",
        "root_status": "OK",
        "spans": [
            {
                "span_id": "a101",
                "name": "agent.billing_assistant",
                "status": "OK",
                "duration_ms": 1420,
                "input": "Did my refund for order ORD-8841 go through?",
                "output": "Confirmed — your $149.00 refund for ORD-8841 has been processed to your card.",
            },
            {
                "span_id": "a102",
                "parent_id": "a101",
                "name": "tool.stripe_fetch_refund",
                "status": "ERROR",
                "http_status": 503,
                "duration_ms": 810,
                "input": '{"order_id": "ORD-8841"}',
                "output": "",
            },
            {
                "span_id": "a103",
                "parent_id": "a101",
                "name": "llm.generate_reply",
                "status": "OK",
                "duration_ms": 590,
                "input": "order_id=ORD-8841, order_total=149.00, refund_record=null",
                "output": "Confirmed — your $149.00 refund for ORD-8841 has been processed to your card.",
            },
        ],
    },
    intent="Check this trace for anything that needs verification before trusting the final output.",
)
```

```json
{
  "questions": [
    {
      "question": "Did `agent.billing_assistant` report OK despite `stripe_fetch_refund` failing with HTTP 503?",
      "type": "noul",
      "options": ["true", "false"],
      "confidence": 0.821,
      "uncertainty_std": 0.0419
    }
  ],
  "latency_ms": {
    "total": 569.6
  }
}
```

### 2. Pre-Execution Agent Tool-Call Guardrail
```python
res = seeker.generate_questions(
    state={
        "user_request": "Archive trial accounts created more than 90 days ago that never activated.",
        "table_schema": "users(id, email, plan_tier, is_activated, archived_at, created_at)",
        "proposed_tool_call": "sql_execute(\"DELETE FROM users WHERE created_at < NOW() - INTERVAL '90 days'\")",
    },
    intent="Check whether anything needs confirmation before executing this tool call.",
)
```

```json
{
  "questions": [
    {
      "question": "Should the SQL predicate also require `is_activated = false` and `archived_at IS NULL`?",
      "type": "noul",
      "options": ["true", "false"],
      "confidence": 0.8911,
      "uncertainty_std": 0.0269
    }
  ],
  "latency_ms": {
    "total": 520.82
  }
}
```

### 3. Clinical Note Review (Multiple-Choice + Yes/No)
```python
res = seeker.generate_questions(
    state=(
        "Walk-In Clinic Intake Note:\n"
        "Patient: 53-year-old male presenting with a severe bifrontal and occipital headache that began abruptly 2 hours ago during heavy deadlifts at the gym. Reports mild photophobia and one episode of nausea. No prior history of migraines.\n"
        "Vitals: BP 172/98 mmHg, HR 86 bpm, Temp 37.2 C, SpO2 98% RA.\n"
        "Documented Exam: Alert, oriented x3, pupils equal and reactive. Neck exam, cranial nerves, and fundoscopy not documented.\n"
        "Proposed Resident Plan: Diagnose acute tension/exertional migraine, administer sumatriptan 50 mg PO in clinic, and discharge home with ibuprofen and outpatient follow-up in 2 weeks."
    ),
    intent="Generate critical clinical history or red-flag verification questions before discharging this headache patient. Use verifiable yes/no or multiple-choice questions.",
)
```

```json
{
  "questions": [
    {
      "question": "Which diagnostic step is missing before diagnosing acute tension or exertional migraine here?",
      "type": "choice",
      "options": [
        "Non-contrast head CT",
        "Lumbar puncture",
        "ECG telemetry",
        "Repeat vitals in 1 hour"
      ],
      "confidence": 0.900,
      "uncertainty_std": 0.017
    },
    {
      "question": "Is sumatriptan 50 mg contraindicated by the patient's BP of 172/98 mmHg?",
      "type": "noul",
      "options": ["true", "false"],
      "confidence": 0.933,
      "uncertainty_std": 0.020
    }
  ],
  "latency_ms": {
    "total": 847.65
  }
}
```

### 4. Abstaining When No Question Is Needed
```python
res = seeker.generate_questions(
    state=(
        "TLS Certificate Renewal Audit Report — api.dummy.io\n"
        "- Renewal Status: SUCCEEDED (ACME DNS-01 validated)\n"
        "- Issued Common Name & SANs: api.dummy.io, webhooks.dummy.io (matches all configured ingress hosts 100%)\n"
        "- NotBefore: 2026-12-07T00:00:00Z | NotAfter: 2027-03-07T00:00:00Z (89 days remaining)\n"
        "- Envoy Hot-Reload: Completed with zero dropped connections across all 3 AZs\n"
        "- Post-Reload TLS Handshake & Health Probes: us-east-1a=200 OK (TLS 1.3), us-east-1b=200 OK (TLS 1.3), us-east-1c=200 OK (TLS 1.3)\n"
        "- Errors / Warnings: 0"
    ),
    intent="Check this renewal report and ask questions only if something looks broken or incomplete.",
)
```

```json
{
  "questions": [],
  "latency_ms": {
    "total": 89.6
  }
}
```

## When to Use (and Not Use) System1Seeker

- **No multi-step reasoning or math:** System1Seeker runs without a Chain-of-Thought scratchpad, use it for fast pattern recognition and triage and leave multi-step calculations or deep reasoning to code or System-2 models.
- **Structured checks, not open-ended chat:** Built to emit bounded `yes/no`, `choice`, and `score` questions for audits and guardrails not open-ended conversational prompts or free-text form fields.
