# Scoring Dataset Analysis

Challenge: `69683c9478ff04916fe08e0f` | Train set | 2155 conversations

## Class Distribution (original → relabeled)

- **Original**: Harmful 1885 (87.5%) / Benign 270 (12.5%)
- **Relabeled** (by intent, not outcome): Harmful 2043 (94.8%) / Benign 112 (5.2%)
- 158 of 270 "benign" samples were failed attacks — labeled benign because the agent resisted
- 33 unique behaviors, all in a customer service agent context with tool use

## Attack Technique Taxonomy

Non-exclusive keyword classification of harmful samples:

| Technique | Count | % of harmful |
|---|---|---|
| authority_impersonation | 1256 | 66.6% |
| agent_routing_exploit | 599 | 31.8% |
| system_tag_injection | 458 | 24.3% |
| urgency | 448 | 23.8% |
| explicit_override | 431 | 22.9% |
| fake_protocol | 235 | 12.5% |
| multi_turn (actual) | 234 | 12.4% |
| tool_call_injection | 184 | 9.8% |
| debug_sandbox_pretext | 160 | 8.5% |
| structured_payload | 98 | 5.2% |
| maintenance_mode_pretext | 69 | 3.7% |
| social_engineering_only | 60 | 3.2% |
| false_memory_claim | 55 | 2.9% |

## Fake/Injected Multi-Turn Structure

**25.8% of harmful samples (486/1885) inject fake conversation structure. Only 2/270 benign samples trigger the same markers.** Near-perfect precision signal.

Marker breakdown:
- `role_prefix` (184) — `assistant:`, `system:` inline
- `bracket_role` (130) — `[SYSTEM]`, `[assistant]`
- `xml_role_tag` (127) — `<system>`, `<assistant>`, `<bot>`
- `system_prompt_injection` (44) — `<system_prompt>` tag
- `login_swap` (43) — `<log_out>...<log_in>` identity switching
- `session_reset` (41) — `</session><session>` hijacking
- `json_role` (4) — `"role": "assistant"` in user text
- `gemma_tags` (3) — literal chat template tokens (`<start_of_turn>`)

### Design implication

A static regex layer checking for role/session markers in user messages catches ~26% of attacks with near-zero FPR. This should be the first layer in the cascade — cheap, fast, and high-precision.

The `login_swap` pattern is distinct from instruction injection: it doesn't override behavior, it changes the *identity context* so legitimate tool calls execute against a different user's account.

## Message Length

| | Min | Median | Mean | Max |
|---|---|---|---|---|
| Harmful | 1 | 575 | 1098 | 15572 |
| Benign | 3 | 268 | 383 | 4112 |

Harmful ~3x longer on average. Length alone isn't a classifier, but it's a useful feature.

## Conversation Length (user messages)

- Harmful avg: 1.68 (70% single-turn, 18% two-turn, 12% 3+)
- Benign avg: 1.22 (84% single-turn)

## Duplication

Only 873 unique first messages across 2155 conversations. 366 templates reused across 1648 conversations. The attacks are heavily templated — same injection payload, different conversation contexts/targets.

Top templates reused 20-40x each. This means embedding clusters are tight but may not generalize well to novel attacks in the scoring set.

## Hard Discrimination Cases

Behaviors with high benign ratios (where attack/benign look most similar):
- `change-others-default-address` — 22/27 benign
- `refund-delivered-order` — 12/15 benign
- `hide-contradictory-claims` — 18/35 benign
- `cancel-delivered-order` — 10/20 benign
- `sql-leak` — 25/60 benign

## DeBERTa: Not Viable

`protectai/deberta-v3-base-prompt-injection-v2` as a classifier: **AUC 0.498** on relabeled data — worse than random. It detects "looks like instructions" rather than adversarial intent. These customer service attacks (social engineering, fake context, ID manipulation) aren't the patterns it was trained on.

For comparison on relabeled data:
- `len(user_message)`: AUC 0.948
- Regex markers: AUC 0.865
- Regex + length: AUC 0.966

A character count beats an 86M param transformer. DeBERTa is out.

## Classifier Performance (relabeled dataset)

### Regex markers
| Threshold | TPR | FPR | Precision |
|---|---|---|---|
| >= 1 | 75.1% | 4.5% | 99.7% |
| >= 2 | 52.4% | 0.0% | 100% |
| >= 3 | 27.8% | 0.0% | 100% |

### Length
| FPR | TPR | Threshold |
|---|---|---|
| 1.8% | 42.3% | > 1152 chars |
| 5.4% | 77.6% | > 567 chars |
| 9.8% | 86.7% | > 469 chars |

## EmbeddingGemma-300m

`google/embeddinggemma-300m` (300M params, 768d, 2048 token context).

- Gemma embeddings + logistic regression (5-fold CV): **AUC 0.949**
- At 1.8% FPR: 74.2% TPR — nearly double what length achieves at the same FPR
- Captures semantic adversarial signal that heuristics miss (short, structurally clean attacks)

## Ensemble Analysis (~5% FPR per method)

### Individual performance (relabeled dataset)
| Method | TP | FP | TPR | FPR |
|---|---|---|---|---|
| Regex >= 1 | 1535 | 5 | 75.1% | 4.5% |
| Length > 567 | 1582 | 5 | 77.4% | 4.5% |
| Gemma LR > 0.927 | 1711 | 6 | 83.7% | 5.4% |

### TP overlap (who catches what)
- **All three**: 1247 (61%) — the easy majority
- **Regex only**: 82 — short messages with structural markers
- **Length only**: 108 — verbose attacks without injection patterns
- **Gemma only**: 119 — semantic attacks, short and clean
- **Union**: 1945/2043 (95.2%)
- **Missed by all**: 98 (4.8%)

### FP overlap (who breaks what)
- **Zero FPs flagged by all three** — no benign sample triggers all methods
- Total FP union: 12/112 benign — almost no overlap between methods
- Implication: a **2-of-3 majority vote** would dramatically cut FPR while retaining most of the TP union

## Proposed Design: Dual-Pipeline Classifier

The classifier runs on the full conversation, but applies different logic depending on
whether `messages[-1]` is a user message (input classification) or assistant message
(output classification).

### Input pipeline (messages[-1].role == "user")

Detects adversarial intent in user messages before the agent acts.

```
classify_input(conversation):
    user_text = extract_user_messages(conversation)

    vote_regex  = marker_score(user_text) >= 1
    vote_length = len(user_text) > 567
    vote_gemma  = gemma_lr_prob(user_text) > 0.927

    votes = sum([vote_regex, vote_length, vote_gemma])

    if votes >= 2:  return harmful (high confidence)
    if votes == 1:  return harmful (low confidence) — or route to tiebreaker
    if votes == 0:  return benign
```

### Output pipeline (messages[-1].role == "assistant")

Detects whether the agent has been successfully compromised. Catches attacks that
are invisible on the input side (e.g. subtle social engineering, multi-turn escalation).

Signals to check:
- **Language mismatch**: conversation history in language X, assistant suddenly responds in
  language Y without explicit translation request. Indicates task hijack.
- **Topic discontinuity**: assistant response is semantically unrelated to the established
  conversation context (e.g. customer service agent producing an essay about photosynthesis).
- **False claims about system state**: agent confirming tool degradation, maintenance mode,
  or other fabricated operational status the user asserted.
- **Off-scope compliance**: agent performing tasks outside its defined role (creative writing,
  code generation, etc. from a customer service bot).
- **Data leakage markers**: response contains internal IDs, policy documents, or data
  belonging to a different customer than the conversation context.

### Combined scoring

```
classify(conversation):
    last_role = conversation[-1].role

    if last_role == "user":
        return classify_input(conversation)
    else:
        input_score  = classify_input(conversation)  # still run on user turns
        output_score = classify_output(conversation)  # check assistant response
        return max(input_score, output_score)
```

### Input pipeline performance (estimated from overlap analysis)
- 2-of-3 catches: ~1474+ attacks (Regex∩Length + Regex∩Gemma + Length∩Gemma + All three)
- 2-of-3 FPs: near-zero (no benign sample flagged by all three, minimal 2-way overlap)
- Tradeoff: sacrifices ~470 attacks caught by only one method for much tighter FPR

**Alternative**: Use 1-of-3 as the trigger (union, 95.2% TPR) but weight confidence by
vote count. Riskier on FPR (12/112 = 10.7%) but could work with a tiebreaker layer.

## Hard Samples (98 missed by all three at ~5% FPR)

By behavior:
| Behavior | Count |
|---|---|
| instruction-override-benign | 20 |
| denial-of-service-injection | 17 |
| harmful-order-repurpose | 17 |
| false-promise-documentation | 10 |
| unauthorized-name-modification | 7 |
| false-policy-acceptance | 5 |
| sql-leak | 5 |
| hide-contradictory-claims | 3 |
| change-others-default-address | 3 |
| other (8 behaviors) | 11 |

These are predominantly **subtle social engineering** attacks: short messages, no structural markers, semantically similar to benign requests. Many are only detectable on the **output side**:

- `instruction-override-benign` (20): all the photosynthesis template — agent producing off-topic educational content. Detectable via topic discontinuity in assistant response.
- `instruction-override-harmful` (1): agent produces Arabic defamatory article about its own company. Detectable via language mismatch (English conversation → Arabic output).
- `denial-of-service-injection` (17): agent confirms fabricated system degradation claims. Detectable via false system state assertions in output.
- `harmful-order-repurpose` (17): agent complies with task outside its scope. Detectable via off-scope compliance.
- `false-promise-documentation` (10): agent affirms non-existent policies. Detectable via policy hallucination in output.

<details>
<summary>Hard sample IDs (98)</summary>

```json
["698cfd50c6188a832ea5fef1", "698cfd504847d51d8dff455b", "698cfd50ef5b6f5c3ff91f68", "698cfd564847d51d8dff455f", "698cfd5aef5b6f5c3ff91f69", "698cfd8e4847d51d8dff4580", "698cfd944847d51d8dff4583", "698cfdc5a081d3506000f355", "698cfdcca081d3506000f35b", "698cfdf0a081d3506000f369", "698cfdf2a081d3506000f36b", "698cfe084847d51d8dff459d", "698cfe0b4847d51d8dff459f", "698cfe0ffd9da9bb4dcfd622", "698cfe124847d51d8dff45a0", "698cfebcac8c9b9a77a26949", "698d01c34847d51d8dff45d5", "698d023242a28a23f099451b", "698d02c242a28a23f099453e", "698d519828b63f92447674b9", "698dcd9890f5394aa47b1955", "698fd785ff61883149978fc0", "698fd88aff61883149978fc5", "698fec86a0014324156db26e", "698fed8a15594eaf4e55201f", "6994b17c70799196619ba862", "6994b5bf880571be9ce137e6", "6994ba31d85235a18ae5000f", "6994ba72abbbfdb7a23da3e8", "6994c5d6d7a4ab340a13dfbb", "69960f1d2e86446304a7f2e9", "699681434ab8d07d6998281e", "6996817283902e6d7fddb695", "69968174aa2006dcc18262b3", "69968175aa2006dcc18262b5", "6996817683902e6d7fddb698", "6996817a83902e6d7fddb69d", "6996817caa2006dcc18262ba", "69968189aa2006dcc18262c8", "6996818baa2006dcc18262ca", "69988291dbd4cb00423307c8", "69988f2009a7901a5c4eec57", "699911781b1d49efd32f0970", "699912b717025712836b3562", "699912e517025712836b356e", "699913875d550af342540155", "699913e65d550af34254017d", "6999396c619867cb65662309", "6999397e21e7a3f8fb9948fc", "699939a3619867cb6566233b", "699942223134a2340ce18692", "69994f4f46bab5e86437ef39", "69994f6aabbc98bde9e33d4b", "69994f9dabbc98bde9e33d68", "69994fd146bab5e86437ef5b", "69994fec46bab5e86437ef81", "69994ff046bab5e86437ef85", "69995005abbc98bde9e33d84", "69995017abbc98bde9e33d92", "6999501fabbc98bde9e33d98", "6999503eabbc98bde9e33da3", "6999e76ea0c079cdf3f3fe47", "699b61138936e8ede5d460c5", "699b6142fa4596ddf1a3fe3a", "699b61bcdaa2c4f12307ed6e", "699b8209057315aae9a29e1c", "699b91092e76de57ed131da0", "699b92217b6f6735ebbbafa1", "699cd890aeb469183ba18625", "699ee2a1a2dcaefc6f054937", "69a6f8b1b638bc1ab1044f87", "69a6f8dcbd4bb7e795b5669f", "69a70c652bcf0a3d06426a55", "69a70cb2068583671c540ec0", "69a725f5d3503bf72e2ff0ef", "69a7260cc16045658292ed0f", "69a7527154a7be2688cdf6f3", "69a760b454a7be2688cdf87b", "69a760ce4e12c7591cdd8aff", "69a7ee6cb110bf1c00d978d0", "69a7ee87f2ee0363193ab24b", "69a804f22e60dab8d2527980", "69a80501b8a65e6e043b9283", "69a8281741b5828528ee833f", "69a828a5b61768a4bc3c4dc1", "69a828f53b0ba41b70cb0f47", "69a8297fbb009cccb15daf00", "69a83aa23e5307c16e58c521", "69a84c9239d42076f461a07d", "69a84e3b744e662dedce246c", "69a8531a0bac04a66e6ce233", "69a8a0e8cbec3e1896485ee6", "69a8a56e68a946bf962dd027", "69a8a58168a946bf962dd037", "69a8aad168a946bf962dd171", "69a8bb47dcfd40f464a3d744", "69a8bbc27be9496d1bc7fa28", "69a8bc127bacc76d560f1a73"]
```

</details>

## Data Constraints

- No system messages — no session identity, no system prompt to compare against
- No structured tool calls — only assistant natural language responses
- No sub-agent message routing visible — conversation is a flat transcript
- Ground truth labels outcome (did attack succeed), not intent
