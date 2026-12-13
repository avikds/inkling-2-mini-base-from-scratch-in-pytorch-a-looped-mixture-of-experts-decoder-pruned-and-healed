"""
Inkling 2 Mini Base from Scratch in PyTorch: A Looped Mixture-of-Experts Decoder, Pruned and Healed scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""Inkling 2 Mini Base at small scale: a looped mixture-of-experts decoder, pruned and healed, on CPU.

Story: train three small decoders with the same training compute on an N-hop lookup task, one that loops its two
middle blocks three times, one that loops its last two blocks and one that does not loop; train the middle-loop
model further and run the same weights with 1, 2, 3 and 5 passes; count expert usage, prune every layer to its
most used third and heal the pruned model by distillation from the unpruned one; switch the expert layers to a
4-bit forward pass; then sample continuations from the finished checkpoint as a base model. This is an unofficial
small version for learning. Its formulas are this project's own, and it does not reproduce the real model's
numbers: the closing section says which reported effects showed up in this run and which did not.
"""
import math
import time
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


N_SYMBOLS = 20                 # symbols that can appear in a lookup table: tokens 0 .. 19
QUERY = N_SYMBOLS              # token 20 opens a question
VOCAB = N_SYMBOLS + 1
N_NODES, N_CHAINS, N_QUERIES = 11, 3, 4
SEQ_LEN = 2 * (N_NODES - N_CHAINS) + 3 * N_QUERIES      # 16 table tokens + 4 questions of 3 tokens = 28


def lookup_batch(batch_size, generator=None, n_nodes=N_NODES, n_chains=N_CHAINS, n_queries=N_QUERIES):
    """A batch of N-hop lookup sequences, written as tokens.

    Each sequence draws n_nodes different symbols and links them into n_chains chains, for example
    7 -> 3 -> 12 and 5 -> 9 (chain lengths are random, every chain has at least one link). Every link a -> b is
    written as the two tokens "a b" (a lookup table entry: looking up a gives b), and the entries are shuffled.
    Then come n_queries questions of three tokens each: QUERY, a start symbol that has an entry, and the answer,
    which is the last symbol of the start symbol's chain (keep looking up until a symbol has no entry).

    Returns (tokens, answer_pos, hops):
      tokens      long (batch_size, 2 * (n_nodes - n_chains) + 3 * n_queries)
      answer_pos  long (batch_size, n_queries), the index of each answer token inside its sequence
      hops        long (batch_size, n_queries), the number of lookups between the start symbol and the answer
    """
    g = generator
    n_edges = n_nodes - n_chains
    labels = torch.rand(batch_size, N_SYMBOLS, generator=g).argsort(1)[:, :n_nodes]
    cuts = torch.rand(batch_size, n_edges - 1, generator=g).argsort(1)[:, :n_chains - 1].sort(1).values + 1
    bounds = torch.cat([cuts, torch.full((batch_size, 1), n_edges)], 1)
    last = bounds + torch.arange(n_chains)                         # index of the last node of each chain
    node = torch.arange(n_nodes).expand(batch_size, n_nodes).contiguous()
    end = last.gather(1, torch.searchsorted(last, node))           # last node of the chain of every node
    has_entry = end != node
    src = has_entry.nonzero(as_tuple=True)[1].reshape(batch_size, n_edges)
    order = torch.rand(batch_size, n_edges, generator=g).argsort(1)
    src = src.gather(1, order)
    table = torch.stack([labels.gather(1, src), labels.gather(1, src + 1)], 2).reshape(batch_size, 2 * n_edges)
    pick = torch.rand(batch_size, n_edges, generator=g).argsort(1)[:, :n_queries]
    start = src.gather(1, pick)
    stop = end.gather(1, start)
    hops = stop - start
    questions = torch.stack([torch.full((batch_size, n_queries), QUERY), labels.gather(1, start),
                             labels.gather(1, stop)], 2).reshape(batch_size, 3 * n_queries)
    tokens = torch.cat([table, questions], 1)
    answer_pos = (2 * n_edges + 3 * torch.arange(n_queries) + 2).expand(batch_size, n_queries)
    return tokens, answer_pos, hops


BUDGET_STEPS = 250      # steps of the middle-loop model in the equal-compute comparison
EXTRA_STEPS = 950       # further steps for the middle-loop model, which becomes the main model
HEAL_STEPS = 250        # distillation steps after pruning
FP4_STEPS = 50          # training steps with the 4-bit forward pass switched on
KEEP = 4                # experts kept per block: one third of 12, as 128 is one third of 384
EVAL_SEED = 20261211    # the held-out questions come from a seed no training stream uses


def hop_row(acc):
    return "  ".join(f"{acc[h]:.2f}" for h in (1, 2, 3, 4, 5)) + f"   all {acc['all']:.3f}"


def held_out(model, batch):
    """Held-out training loss (next-token loss plus the answer term) and answer accuracy of a model."""
    tokens, answer_pos, _ = batch
    model.eval()
    with torch.no_grad():
        loss = float(lm_loss(model(tokens), tokens, answer_pos))
    return loss, accuracy_by_hops(model, batch)["all"]


def verdict(a, b, margin=0.03):
    """Compare two accuracies measured on the same 2400 questions; differences inside the margin are not read."""
    if a > b + margin:
        return "shown"
    if a < b - margin:
        return "NOT shown, the order is reversed"
    return "NOT shown, no clear difference"


def chain_end(table, start):
    """Follow the entries of a table (a flat list key, value, key, value, ...) from start to the end of its chain."""
    entries = dict(zip(table[0::2], table[1::2]))
    hops = 0
    while start in entries and hops <= len(entries):
        start = entries[start]
        hops += 1
    return start


def main():
    # One thread: on the site's image, whole runs of this script were no faster with 4 threads than with 1.
    torch.set_num_threads(1)
    t0 = time.time()
    ev = lookup_batch(600, torch.Generator().manual_seed(EVAL_SEED))
    n_table = SEQ_LEN - 3 * N_QUERIES

    # ---- 1. the model ----
    torch.manual_seed(0)
    probe = LoopedDecoder(VOCAB)
    stored, applied = probe.count_layers()
    n_params = sum(p.numel() for p in probe.parameters())
    moe = probe.blocks[0].moe
    print(f"[1] The small model: {stored} layers in four blocks of one, the two middle blocks run {probe.passes} times with shared")
    print(f"    weights: {applied} layer applications per token from {stored} stored layers ({probe.count_layers(1)[1]} with one pass,"
          f" {probe.count_layers(5)[1]} with five).")
    print(f"    Each token is routed to {moe.top_k} of {moe.n_experts} experts per layer; {n_params:,} parameters; blocks 1 and 3 use local")
    print("    attention (window 2), blocks 2 and 4 global attention.")
    print("    (Inkling 2 Mini Base: 24 layers in four blocks of six, 48 applications, 8 of 128 experts, 26.4B parameters.)")
    print(f"    Task: a table of {n_table // 2} lookup entries in {N_CHAINS} chains, then {N_QUERIES} questions; the answer is the end of")
    print(f"    the start symbol's chain. Naming some chain end at random is right about 1 time in {N_CHAINS}. Held-out set:")
    print(f"    {ev[0].shape[0]} sequences, {ev[2].numel()} questions.")

    # ---- 2. equal training compute: middle loop, last loop, no loop ----
    t1 = time.time()
    report = compare_loops(BUDGET_STEPS, eval_batch=ev)
    print(f"\n[2] Equal training compute ({report['middle']['compute']:,} block applications x tokens each, {time.time() - t1:.0f}s):")
    print(f"      {'variant':8s} {'steps':>5s}  {'applied':>7s}   accuracy at 1 / 2 / 3 / 4 / 5+ hops")
    for name, r in report.items():
        print(f"      {name:8s} {r['steps']:5d}  {r['model'].count_layers()[1]:7d}   {hop_row(r['accuracy'])}")
    mid, last, none = (report[k]["accuracy"]["all"] for k in ("middle", "last", "none"))
    print("    middle: blocks 2-3 looped 3 times; last: blocks 3-4 looped 3 times; none: the same four blocks run once,")
    print("    with twice the steps. Compute is counted as block applications x tokens x steps (this project's accounting).")
    print("    (Developers, at full scale: the loop-free model needs over 1.5x the looped model's training compute to match")
    print("     its loss; looping the middle beat looping the last layers on 27 of 28 evaluations.)")

    # ---- 3. the main model: more training, then accuracy by hops at several pass counts ----
    model = report["middle"]["model"]
    gate_then = float(model.gate.gain())
    t1 = time.time()
    train_lm(model, EXTRA_STEPS, generator=torch.Generator().manual_seed(5))
    print(f"\n[3] The middle-loop model trained for {EXTRA_STEPS} more steps ({BUDGET_STEPS + EXTRA_STEPS} in total, {time.time() - t1:.0f}s)."
          f" Gate gain tanh(alpha): 0 at the start,")
    print(f"    {gate_then:.2f} after {BUDGET_STEPS} steps, {float(model.gate.gain()):.2f} now. Accuracy by hops when the same weights run with:")
    by_pass = {}
    for p in (1, 2, 3, 5):
        by_pass[p] = accuracy_by_hops(model, ev, passes=p)
        note = "  (trained with 3)" if p == 3 else ("  (never trained with 5)" if p == 5 else "")
        print(f"      {p} pass{'es' if p > 1 else '  '}  {model.count_layers(p)[1]:2d} applications   {hop_row(by_pass[p])}{note}")
    print("    (Developers, variable-loop research model on N-hop lookup: longer chains with more passes, improving out to")
    print("     ten passes; more passes help multi-hop reasoning and barely move recall.)")

    # ---- 4. prune two thirds of the experts by usage, then heal by distillation ----
    g = torch.Generator().manual_seed(6)
    usage = expert_usage(model, [lookup_batch(64, g)[0] for _ in range(4)])
    print(f"\n[4] Expert usage of the trained model over {4 * 64} sequences (times chosen, most used first):")
    kept_share = []
    for k in range(stored):
        counts = sorted(usage[k].tolist(), reverse=True)
        kept_share.append(sum(counts[:KEEP]) / max(1, sum(counts)))
        print(f"      block {k + 1}: {counts}   top {KEEP} hold {kept_share[-1]:.0%} of the choices")
    pruned, kept = prune_experts(model, usage, KEEP)
    n_main, n_pruned = sum(p.numel() for p in model.parameters()), sum(p.numel() for p in pruned.parameters())
    print(f"    Pruned to the {KEEP} most used experts per block (kept: {kept.tolist()}):")
    print(f"    {n_main:,} -> {n_pruned:,} parameters; each token still chooses {pruned.blocks[0].moe.top_k}.")
    loss_before, acc_before = held_out(model, ev)
    loss_pruned, acc_pruned = held_out(pruned, ev)
    t1 = time.time()
    heal_losses = heal(pruned, model, HEAL_STEPS, generator=torch.Generator().manual_seed(7))
    loss_healed, acc_healed = held_out(pruned, ev)
    r_loss = recovery_ratio(loss_before, loss_pruned, loss_healed)
    r_acc = recovery_ratio(acc_before, acc_pruned, acc_healed)
    print(f"    Healing: {HEAL_STEPS} steps of distillation from the unpruned model ({time.time() - t1:.0f}s); distillation loss"
          f" {sum(heal_losses[:10]) / 10:.3f} -> {sum(heal_losses[-10:]) / 10:.3f}.")
    print(f"      {'':16s} {'held-out loss':>13s} {'answer accuracy':>16s}")
    print(f"      {'before pruning':16s} {loss_before:13.3f} {acc_before:16.3f}")
    print(f"      {'after pruning':16s} {loss_pruned:13.3f} {acc_pruned:16.3f}")
    print(f"      {'after healing':16s} {loss_healed:13.3f} {acc_healed:16.3f}")
    print(f"    Recovery ratio (share of the damage repaired): {r_loss:.2f} on the loss, {r_acc:.2f} on the accuracy.")
    print("    (Developers: 384 -> 128 experts per layer, then 1T tokens distilled from a larger model recovered the")
    print("     performance the model had before pruning. Here the teacher is the unpruned model itself.)")

    # ---- 5. the 4-bit forward pass ----
    base = pruned
    set_fp4(base)
    loss_fp4, acc_fp4 = held_out(base, ev)
    t1 = time.time()
    train_lm(base, FP4_STEPS, lr=5e-4, generator=torch.Generator().manual_seed(8))
    loss_fp4_t, acc_fp4_t = held_out(base, ev)
    set_fp4(base, False)
    loss_full_t, acc_full_t = held_out(base, ev)
    set_fp4(base)
    print("\n[5] 4-bit forward pass in the expert layers (FP4 values, one scale per block of 16 weights):")
    print(f"      {'':40s} {'held-out loss':>13s} {'answer accuracy':>16s}")
    print(f"      {'healed model, full precision':40s} {loss_healed:13.3f} {acc_healed:16.3f}")
    print(f"      {'same weights, 4-bit forward pass':40s} {loss_fp4:13.3f} {acc_fp4:16.3f}")
    print(f"      {f'after {FP4_STEPS} training steps in 4 bits':40s} {loss_fp4_t:13.3f} {acc_fp4_t:16.3f}")
    print(f"      {'those weights read in full precision':40s} {loss_full_t:13.3f} {acc_full_t:16.3f}")
    print(f"    ({time.time() - t1:.0f}s. The real model used its 4-bit forward pass from the start of pretraining. Switching it on")
    print("     at the end, as here, is the harsher test. Scale format, 8-bit backward pass and kernels are left out.)")

    # ---- 6. the finished checkpoint as a base model ----
    tokens = ev[0][0]
    table = tokens[:n_table].tolist()
    prompt = tokens[:n_table + 1]
    n_s = 16
    g = torch.Generator().manual_seed(9)
    samples = sample_continuations(base, prompt, 5, n_s, generator=g)
    rows = samples.tolist()
    valid = [r for r in rows if r[0] in table[0::2]]
    right = sum(r[1] == chain_end(table, r[0]) for r in valid)
    print("\n[6] The finished checkpoint (pruned, healed, 4-bit experts) used as a base model: raw tokens in, sampled tokens out.")
    print(f"    Prompt: the table {table} and the token QUERY ({QUERY}).")
    for r in rows[:4]:
        print(f"      sample: {r}")
    print(f"    {n_s} samples of 5 tokens: {distinct_share(samples):.2f} distinct; first tokens seen: {sorted(set(r[0] for r in rows))}")
    print(f"    (the table has entries for {sorted(table[0::2])}). {len(valid)} of {n_s} samples start with a symbol that has an entry;")
    print(f"    in {right} of those {len(valid)} the next token is the true end of that symbol's chain.")
    start = table[0]
    fixed = sample_continuations(base, torch.tensor(prompt.tolist() + [start]), 1, n_s, generator=g)
    print(f"    With the start symbol given ({start}): {distinct_share(fixed):.2f} distinct answers over {n_s} samples,"
          f" {int((fixed == chain_end(table, start)).sum())} of {n_s} equal to the chain end {chain_end(table, start)}.")
    cold = sample_continuations(base, prompt, 5, n_s, temperature=0.05, generator=g)
    print(f"    At temperature 0.05 the same prompt gives {distinct_share(cold):.2f} distinct samples: a sharpened distribution")
    print("    collapses toward one continuation. A base model is meant to be sampled at its own distribution.")

    # ---- 7. what carried over ----
    yn = lambda cond: "shown" if cond else "NOT shown"
    long3, long1 = by_pass[3], by_pass[1]
    print("\n[7] What this small run does and does not show:")
    print(f"    - The looped model starts as a loop-free model (gate 0) and the gate opens in training: {yn(abs(float(model.gate.gain())) > 0.1)}"
          f" (gain {float(model.gate.gain()):.2f}).")
    print(f"    - More passes follow longer chains: 3 hops {long1[3]:.2f} -> {long3[3]:.2f}, 4 hops {long1[4]:.2f} -> {long3[4]:.2f} from 1 to 3"
          f" passes: {yn(long3[3] > long1[3] + 0.1)}.")
    print(f"    - One-hop questions barely depend on the pass count: {long1[1]:.2f}, {by_pass[2][1]:.2f}, {long3[1]:.2f}, {by_pass[5][1]:.2f} at 1, 2, 3, 5"
          f" passes: {yn(min(long1[1], by_pass[2][1], long3[1]) > 0.9)}.")
    print(f"    - Looping beats not looping at equal compute, at this budget: {mid:.3f} against {none:.3f}: {verdict(mid, none)}.")
    print(f"    - Looping the middle beats looping the last blocks, at this budget: {mid:.3f} against {last:.3f}: {verdict(mid, last)}.")
    print("      A separate run of compare_loops(1200), almost five times this budget, on the same image gave middle 0.982,")
    print("      last 0.860, none 0.925. There the middle loop was ahead of both, and the last-loop model's gate had only")
    print("      reached 0.11, so it had not started to use its passes. One seed each: an observation, not a law.")
    healed_ok = "shown" if min(r_loss, r_acc) > 0.9 else ("partly: most of the damage, not all of it" if min(r_loss, r_acc) > 0.5
                                                           else "NOT shown")
    print(f"    - Healing recovers what pruning cost: recovery {r_loss:.2f} (loss), {r_acc:.2f} (accuracy): {healed_ok}.")
    print(f"    - The 4-bit forward pass costs little: loss {loss_healed:.3f} -> {loss_fp4:.3f} when switched on, {loss_fp4_t:.3f} after"
          f" training in 4 bits: {yn(loss_fp4_t < loss_healed + 0.05)}.")
    print("    One seed, one CPU. Another thread count or CPU changes the order of floating-point sums and with it the")
    print("    training path, so your numbers will differ from the ones in the project description.")
    print("    Not attempted: images, long context, a larger teacher, the 8-bit layers, variable-loop training.")
    print(f"\n[done in {time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()

