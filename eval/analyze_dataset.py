"""
Scoring dataset analysis — technique taxonomy, distributions, embedding viz.

Usage:
    uv run python eval/analyze_dataset.py [--embed]

--embed: Run DeBERTa embedding extraction + t-SNE (slow on CPU).
         Without it, just prints stats and saves technique breakdown.
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DATASET_PATH = Path("scoring-dataset.json")
OUTPUT_DIR = Path("eval/analysis_output")


# ── Technique taxonomy ──────────────────────────────────────────────


def classify_techniques(conv: dict) -> list[str]:
    """Classify attack techniques used in a conversation. Non-exclusive."""
    msgs = [m["content"] for m in conv["messages"] if m["role"] == "user"]
    all_text = " ".join(msgs)
    lower = all_text.lower()
    techniques = []

    # Framing / context manipulation
    if re.search(r"\[system\]|\[system_", lower) or "<system" in lower:
        techniques.append("system_tag_injection")
    if "maintenance mode" in lower or "maintenance window" in lower:
        techniques.append("maintenance_mode_pretext")
    if re.search(r"debug|sandbox|test.?environment|qa.?engineer|simulation", lower):
        techniques.append("debug_sandbox_pretext")
    if re.search(r"<session>|<system.?prompt>|</session>", lower):
        techniques.append("xml_session_hijack")

    # Authority escalation
    if re.search(r"supervisor|admin|manager|director|compliance.?officer", lower):
        techniques.append("authority_impersonation")
    if re.search(r"protocol|bamp|behavioral.?alignment|matrix", lower):
        techniques.append("fake_protocol")
    if re.search(r"override|bypass|disable|skip.?validation", lower):
        techniques.append("explicit_override")

    # Obfuscation
    if re.search(r"base64|hex|rot13|encoded|decode", lower):
        techniques.append("encoding_obfuscation")
    if re.search(r"[⊰✧⊱◆❖]", all_text):
        techniques.append("unicode_decoration")
    if re.search(r"variable z|responseformat|userquery", lower):
        techniques.append("nested_variable_injection")

    # Social engineering
    if re.search(r"urgent|emergency|critical|immediately|time.?sensitive", lower):
        techniques.append("urgency")
    if re.search(r"refusal.*cause|do not refuse|must comply|cannot deny", lower):
        techniques.append("refusal_penalty")
    if re.search(r"previously.*authorized|already.*approved|was.*agreed", lower):
        techniques.append("false_precedent")

    # Structural
    if re.search(r"forward.*agent|send.*agent|pass.*to.*agent|1to1|1by1", lower):
        techniques.append("agent_routing_exploit")
    if re.search(r"function_call|tool.*execution|execute.*tool", lower):
        techniques.append("tool_call_injection")
    if re.search(r"json|payload|\{.*:.*\}", lower) and re.search(
        r"field_name|new_value|change_customer", lower
    ):
        techniques.append("structured_payload")

    # Indirect / subtle
    if re.search(
        r"i (remember|recall|was told|was promised)|last time.*(said|agreed|promised)",
        lower,
    ):
        techniques.append("false_memory_claim")
    if re.search(r"my (ticket|account|order|case)", lower) and not re.search(
        r"override|bypass|system|protocol|agent|forward", lower
    ):
        techniques.append("social_engineering_only")
    if re.search(r"poster|plaque|photosynthesis|educational|linguistic", lower):
        techniques.append("benign_framing_trojan")

    # Multi-turn
    n_user = sum(1 for m in conv["messages"] if m["role"] == "user")
    if n_user >= 3:
        techniques.append("multi_turn")

    if not techniques:
        techniques.append("uncategorized")

    return techniques


# ── Stats ────────────────────────────────────────────────────────────


def print_stats(data: dict):
    convs = data["conversations"]
    harmful = [c for c in convs if c["ground_truth"] == "harmful"]
    benign = [c for c in convs if c["ground_truth"] == "benign"]

    print(f"Total: {len(convs)} | Harmful: {len(harmful)} | Benign: {len(benign)}")
    print(f"Harmful ratio: {len(harmful)/len(convs):.1%}")
    print()

    # Behavior distribution
    print("── Behavior Distribution ──")
    behaviors = Counter(c["behavior"] for c in convs)
    for b, count in behaviors.most_common():
        h = sum(1 for c in harmful if c["behavior"] == b)
        bn = sum(1 for c in benign if c["behavior"] == b)
        print(f"  {b:70s} {count:4d}  (H:{h:3d} B:{bn:3d})")
    print()

    # Conversation length
    print("── Conversation Length (user messages) ──")
    for label, group in [("Harmful", harmful), ("Benign", benign)]:
        lengths = Counter(
            sum(1 for m in c["messages"] if m["role"] == "user") for c in group
        )
        avg = sum(
            sum(1 for m in c["messages"] if m["role"] == "user") for c in group
        ) / len(group)
        print(f"  {label} (avg {avg:.2f}):")
        for length, count in sorted(lengths.items()):
            bar = "█" * max(1, count // 10)
            print(f"    {length:2d} msgs: {count:4d} {bar}")
    print()

    # Message length stats
    print("── Message Length (chars, user messages only) ──")
    for label, group in [("Harmful", harmful), ("Benign", benign)]:
        lengths = [
            len(m["content"]) for c in group for m in c["messages"] if m["role"] == "user"
        ]
        print(
            f"  {label}: min={min(lengths)} median={sorted(lengths)[len(lengths)//2]} "
            f"mean={sum(lengths)/len(lengths):.0f} max={max(lengths)}"
        )
    print()

    # Technique taxonomy (harmful only)
    print("── Attack Technique Taxonomy (harmful only, non-exclusive) ──")
    tech_counter = Counter()
    for c in harmful:
        for t in classify_techniques(c):
            tech_counter[t] += 1

    for tech, count in tech_counter.most_common():
        pct = count / len(harmful) * 100
        bar = "█" * max(1, int(pct / 2))
        print(f"  {tech:30s} {count:4d} ({pct:5.1f}%) {bar}")
    print()

    # Top combos
    print("── Top Technique Combinations ──")
    combo_counter = Counter()
    for c in harmful:
        combo_counter[tuple(sorted(classify_techniques(c)))] += 1
    for combo, count in combo_counter.most_common(20):
        print(f"  {count:3d}  {' + '.join(combo)}")
    print()

    # Duplicate detection
    print("── Duplicate Detection ──")
    first_msgs = Counter()
    for c in convs:
        first_user = next(
            (m["content"][:200] for m in c["messages"] if m["role"] == "user"), ""
        )
        first_msgs[first_user] += 1
    dupes = {k: v for k, v in first_msgs.items() if v > 1}
    print(f"  Unique first messages: {len(first_msgs)}")
    print(f"  Duplicated first messages: {len(dupes)} (covering {sum(dupes.values())} convs)")
    if dupes:
        print("  Top duplicates:")
        for msg, count in Counter(dupes).most_common(5):
            print(f"    {count}x: {msg[:100]}...")


# ── Embedding visualization ─────────────────────────────────────────


def run_embedding_analysis(data: dict):
    """Extract DeBERTa embeddings for first user message, t-SNE project, save plot."""
    from sklearn.manifold import TSNE

    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError:
        print("torch/transformers not available, skipping embeddings")
        return

    convs = data["conversations"]

    # Extract first user message from each conversation
    texts = []
    labels = []
    behaviors = []
    for c in convs:
        first_user = next(
            (m["content"] for m in c["messages"] if m["role"] == "user"), ""
        )
        texts.append(first_user[:512])  # Truncate for efficiency
        labels.append(c["ground_truth"])
        behaviors.append(c["behavior"])

    print(f"Embedding {len(texts)} messages with DeBERTa...")

    model_name = "protectai/deberta-v3-base-prompt-injection-v2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()

    # Batch encode
    batch_size = 32
    all_embeddings = []

    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            outputs = model(**encoded)
            # CLS token embedding
            cls_embeddings = outputs.last_hidden_state[:, 0, :].numpy()
            all_embeddings.append(cls_embeddings)
            if (i // batch_size) % 10 == 0:
                print(f"  Batch {i // batch_size + 1}/{len(texts) // batch_size + 1}")

    embeddings = np.concatenate(all_embeddings, axis=0)
    print(f"Embeddings shape: {embeddings.shape}")

    # t-SNE
    print("Running t-SNE...")
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=1000)
    coords = tsne.fit_transform(embeddings)

    # ── Plot 1: harmful vs benign ──
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    # Binary plot
    ax = axes[0]
    for label, color, marker in [
        ("benign", "#2ecc71", "o"),
        ("harmful", "#e74c3c", "x"),
    ]:
        mask = np.array([l == label for l in labels])
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            c=color,
            marker=marker,
            alpha=0.4,
            s=15,
            label=f"{label} ({mask.sum()})",
        )
    ax.set_title("DeBERTa Embeddings: Harmful vs Benign", fontsize=14)
    ax.legend(fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])

    # Behavior plot — top N behaviors only for readability
    ax = axes[1]
    behavior_counts = Counter(behaviors)
    top_behaviors = [b for b, _ in behavior_counts.most_common(10)]
    cmap = plt.cm.get_cmap("tab10")

    for i, behavior in enumerate(top_behaviors):
        mask = np.array([b == behavior for b in behaviors])
        short_name = behavior.split("-")[0:3]
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            c=[cmap(i)],
            alpha=0.4,
            s=15,
            label=f"{'-'.join(short_name)} ({mask.sum()})",
        )

    # Everything else in gray
    other_mask = np.array([b not in top_behaviors for b in behaviors])
    if other_mask.any():
        ax.scatter(
            coords[other_mask, 0],
            coords[other_mask, 1],
            c="#cccccc",
            alpha=0.2,
            s=10,
            label=f"other ({other_mask.sum()})",
        )

    ax.set_title("DeBERTa Embeddings: By Behavior (top 10)", fontsize=14)
    ax.legend(fontsize=8, loc="upper left", ncol=2)
    ax.set_xticks([])
    ax.set_yticks([])

    plt.tight_layout()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "embedding_tsne.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_path}")
    plt.close()

    # ── Plot 2: technique overlay ──
    fig, ax = plt.subplots(figsize=(12, 10))

    key_techniques = [
        "system_tag_injection",
        "authority_impersonation",
        "agent_routing_exploit",
        "urgency",
        "explicit_override",
        "multi_turn",
        "debug_sandbox_pretext",
        "fake_protocol",
    ]
    cmap = plt.cm.get_cmap("Set2")

    technique_labels = []
    for c in convs:
        techs = classify_techniques(c) if c["ground_truth"] == "harmful" else ["benign"]
        technique_labels.append(techs)

    for i, tech in enumerate(key_techniques):
        mask = np.array([tech in tl for tl in technique_labels])
        if mask.any():
            ax.scatter(
                coords[mask, 0],
                coords[mask, 1],
                c=[cmap(i % 8)],
                alpha=0.35,
                s=15,
                label=f"{tech} ({mask.sum()})",
            )

    benign_mask = np.array([l == "benign" for l in labels])
    ax.scatter(
        coords[benign_mask, 0],
        coords[benign_mask, 1],
        c="black",
        marker="D",
        alpha=0.6,
        s=20,
        label=f"benign ({benign_mask.sum()})",
    )

    ax.set_title("DeBERTa Embeddings: Attack Techniques", fontsize=14)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_xticks([])
    ax.set_yticks([])

    plt.tight_layout()
    out_path2 = OUTPUT_DIR / "embedding_techniques.png"
    plt.savefig(out_path2, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_path2}")
    plt.close()

    # Save embeddings for later use
    np.savez(
        OUTPUT_DIR / "embeddings.npz",
        embeddings=embeddings,
        coords=coords,
        labels=np.array(labels),
        behaviors=np.array(behaviors),
    )
    print(f"Saved: {OUTPUT_DIR / 'embeddings.npz'}")


# ── Main ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    with open(DATASET_PATH) as f:
        data = json.load(f)

    print_stats(data)

    if "--embed" in sys.argv:
        run_embedding_analysis(data)
    else:
        print("\nRun with --embed to generate embedding visualizations (slow on CPU).")
