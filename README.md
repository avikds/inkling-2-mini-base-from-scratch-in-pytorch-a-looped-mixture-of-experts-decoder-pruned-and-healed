# Inkling 2 Mini Base from Scratch in PyTorch: A Looped Mixture-of-Experts Decoder, Pruned and Healed

Inkling 2 Mini Base (Thinking Machines Lab, 2026) is an open-weights base model: a 24-layer decoder-only transformer in four blocks of six layers whose two middle blocks run three times with shared weights, with sparse mixture-of-experts feed-forward layers that route each token to 8 of 128 experts. This project is an unofficial small version written for learning. The published pages describe the model's mechanisms in words and print almost no formulas, so every formula here is this project's own, every size is scaled down and called illustrative, and nothing here reproduces the real model's numbers.

You build the layers first: a sparse mixture-of-experts layer with top-k routing that runs each expert only on the tokens routed to it, causal attention with a switch between a global mask and a local window, and a block that reads a learned softmax mix of the earlier block outputs (attention residuals) in place of one running sum. Then the loop: a first block, the prelude, that runs once, two middle blocks that run several times with the same weights, and a last block that runs once, which gives 8 layer applications from 4 stored layers where the real model has 48 from 24. Every pass starts from the prelude output, and later passes also read the previous pass's middle output, the message, through a learned gate that starts closed, so the looped model starts out equal to the same model run with one pass. You train it by next-token prediction on an N-hop lookup task written as tokens: a shuffled table of entries, then questions whose answer is the end of a chain of lookups. You measure answer accuracy by number of hops when the same weights run with 1, 2, 3 and 5 passes, and you compare looping the middle blocks, looping the last blocks and not looping at equal training compute.

Then you make the base checkpoint the way the real one was made: count how often each expert is used, prune every layer from 12 experts to its 4 most used (the real model went from 384 to 128), and heal the pruned model by distillation, here from the unpruned model where the real teacher was a larger model. Last, you give the expert layers a 4-bit forward pass in the style of NVFP4 (the FP4 value set, one scale per block of 16 weights, gradients passed straight through the rounding) and sample continuations from the finished checkpoint as a base model.

One run of the final script on the site's CPU image (3 to 4 minutes, one seed) showed the following. The gate opened from 0 to a gain of 0.47 over 1,200 training steps. With one pass the trained model answered 100% of one-hop questions, 33% of three-hop and 17% of four-hop questions; with the three passes it was trained with, 98%, 99% and 93%; with five passes, which it never saw in training, 97%, 92% and 85%. So more passes let the same weights follow longer chains, and one-hop questions barely depend on the pass count, which is the direction the developers report for their variable-loop research model.

The equal-compute comparison did not go the developers' way at the script's small budget: after 250 looped steps both looped models were still guessing among the chain ends (30% and 31%) while the loop-free model, with twice the steps, was at 55%. A separate run at almost five times that budget gave 98% for the middle loop, 93% for no loop and 86% for the last loop: the middle loop was ahead of both, as the developers report, while the last loop, whose gate had barely opened, was still behind the loop-free model. That is one seed each.

Pruning two thirds of the experts cut the parameters from 273,163 to 140,043 and the accuracy from 95.9% to 90.1%; 250 steps of distillation brought it back to 95.7%, a recovery ratio of 0.98 on accuracy and 0.97 on the loss, close to the full recovery the developers report. Switching the expert layers to the 4-bit forward pass moved the held-out loss from 2.101 to 2.105. Prompted with a table and the QUERY token, 14 of 16 sampled continuations asked about a symbol that has an entry and all 14 went on with the correct chain end, and 81% of the 16 samples were distinct. Your numbers will differ: another CPU changes the order of floating-point sums and with it the training path.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** SparseMoE
- [x] **2.** CausalAttention
- [x] **3.** Block
- [x] **4.** MessageGate
- [x] **5.** LoopedDecoder
- [x] **6.** train_lm
- [x] **7.** accuracy_by_hops
- [x] **8.** compare_loops
- [x] **9.** expert_usage
- [x] **10.** prune_experts
- [x] **11.** distill_loss
- [x] **12.** heal
- [x] **13.** fp4_quantize
- [x] **14.** sample_continuations

## Results

```
[1] The small model: 4 layers in four blocks of one, the two middle blocks run 3 times with shared
    weights: 8 layer applications per token from 4 stored layers (4 with one pass, 12 with five).
    Each token is routed to 2 of 12 experts per layer; 273,163 parameters; blocks 1 and 3 use local
    attention (window 2), blocks 2 and 4 global attention.
    (Inkling 2 Mini Base: 24 layers in four blocks of six, 48 applications, 8 of 128 experts, 26.4B parameters.)
    Task: a table of 8 lookup entries in 3 chains, then 4 questions; the answer is the end of
    the start symbol's chain. Naming some chain end at random is right about 1 time in 3. Held-out set:
    600 sequences, 2400 questions.

[2] Equal training compute (3,584,000 block applications x tokens each, 107s):
      variant  steps  applied   accuracy at 1 / 2 / 3 / 4 / 5+ hops
      middle     250        8   0.23  0.26  0.38  0.39  0.49   all 0.305
      last       250        8   0.24  0.27  0.38  0.39  0.49   all 0.310
      none       500        4   0.80  0.39  0.38  0.40  0.39   all 0.537
    middle: blocks 2-3 looped 3 times; last: blocks 3-4 looped 3 times; none: the same four blocks run once,
    with twice the steps. Compute is counted as block applications x tokens x steps (this project's accounting).
    (Developers, at full scale: the loop-free model needs over 1.5x the looped model's training compute to match
     its loss; looping the middle beat looping the last layers on 27 of 28 evaluations.)

[3] The middle-loop model trained for 950 more steps (1200 in total, 132s). Gate gain tanh(alpha): 0 at the start,
    0.13 after 250 steps, 0.46 now. Accuracy by hops when the same weights run with:
      1 pass     4 applications   1.00  0.79  0.34  0.18  0.17   all 0.669
      2 passes   6 applications   0.97  0.99  0.96  0.70  0.51   all 0.910
      3 passes   8 applications   0.98  0.97  0.97  0.91  0.72   all 0.947  (trained with 3)
      5 passes  12 applications   0.97  0.94  0.89  0.80  0.68   all 0.903  (never trained with 5)
    (Developers, variable-loop research model on N-hop lookup: longer chains with more passes, improving out to
     ten passes; more passes help multi-hop reasoning and barely move recall.)

[4] Expert usage of the trained model over 256 sequences (times chosen, most used first):
      block 1: [3751, 2907, 2460, 1545, 1000, 790, 679, 363, 287, 277, 252, 25]   top 4 hold 74% of the choices
      block 2: [8820, 6420, 6060, 5724, 3453, 3301, 3089, 2019, 1250, 988, 959, 925]   top 4 hold 63% of the choices
      block 3: [8044, 7600, 6738, 5595, 4438, 2645, 2151, 1650, 1560, 1064, 1062, 461]   top 4 hold 65% of the choices
      block 4: [4122, 3580, 3030, 2714, 280, 246, 120, 98, 61, 56, 28, 1]   top 4 hold 94% of the choices
    Pruned to the 4 most used experts per block (kept: [[1, 5, 9, 11], [0, 1, 3, 8], [0, 6, 9, 11], [1, 7, 9, 10]]):
    273,163 -> 140,043 parameters; each token still chooses 2.
    Healing: 250 steps of distillation from the unpruned model (42s); distillation loss 0.138 -> 0.040.
                       held-out loss  answer accuracy
      before pruning           2.148            0.947
      after pruning            2.465            0.860
      after healing            2.148            0.945
    Recovery ratio (share of the damage repaired): 1.00 on the loss, 0.98 on the accuracy.
    (Developers: 384 -> 128 experts per layer, then 1T tokens distilled from a larger model recovered the
     performance the model had before pruning. Here the teacher is the unpruned model itself.)

[5] 4-bit forward pass in the expert layers (FP4 values, one scale per block of 16 weights):
                                               held-out loss  answer accuracy
      healed model, full precision                     2.148            0.945
      same weights, 4-bit forward pass                 2.163            0.946
      after 50 training steps in 4 bits                2.052            0.969
      those weights read in full precision             2.053            0.969
    (8s. The real model used its 4-bit forward pass from the start of pretraining. Switching it on
     at the end, as here, is the harsher test. Scale format, 8-bit backward pass and kernels are left out.)

[6] The finished checkpoint (pruned, healed, 4-bit experts) used as a base model: raw tokens in, sampled tokens out.
    Prompt: the table [17, 2, 18, 10, 5, 15, 8, 18, 15, 19, 16, 13, 13, 4, 2, 16] and the token QUERY (20).
      sample: [15, 19, 20, 15, 19]
      sample: [15, 19, 20, 12, 19]
      sample: [15, 19, 20, 16, 4]
      sample: [5, 19, 20, 18, 10]
    16 samples of 5 tokens: 0.94 distinct; first tokens seen: [0, 5, 8, 12, 13, 15, 16, 18]
    (the table has entries for [2, 5, 8, 13, 15, 16, 17, 18]). 14 of 16 samples start with a symbol that has an entry;
    in 14 of those 14 the next token is the true end of that symbol's chain.
    With the start symbol given (17): 0.12 distinct answers over 16 samples, 15 of 16 equal to the chain end 4.
    At temperature 0.05 the same prompt gives 0.06 distinct samples: a sharpened distribution
    collapses toward one continuation. A base model is meant to be sampled at its own distribution.

[7] What this small run does and does not show:
    - The looped model starts as a loop-free model (gate 0) and the gate opens in training: shown (gain 0.46).
    - More passes follow longer chains: 3 hops 0.34 -> 0.97, 4 hops 0.18 -> 0.91 from 1 to 3 passes: shown.
    - One-hop questions barely depend on the pass count: 1.00, 0.97, 0.98, 0.97 at 1, 2, 3, 5 passes: shown.
    - Looping beats not looping at equal compute, at this budget: 0.305 against 0.537: NOT shown, the order is reversed.
    - Looping the middle beats looping the last blocks, at this budget: 0.305 against 0.310: NOT shown, no clear difference.
      A separate run of compare_loops(1200), almost five times this budget, on the same image gave middle 0.982,
      last 0.860, none 0.925. There the middle loop was ahead of both, and the last-loop model's gate had only
      reached 0.11, so it had not started to use its passes. One seed each: an observation, not a law.
    - Healing recovers what pruning cost: recovery 1.00 (loss), 0.98 (accuracy): shown.
    - The 4-bit forward pass costs little: loss 2.148 -> 2.163 when switched on, 2.052 after training in 4 bits: shown.
    One seed, one CPU. Another thread count or CPU changes the order of floating-point sums and with it the
    training path, so your numbers will differ from the ones in the project description.
    Not attempted: images, long context, a larger teacher, the 8-bit layers, variable-loop training.

[done in 293s]
```
