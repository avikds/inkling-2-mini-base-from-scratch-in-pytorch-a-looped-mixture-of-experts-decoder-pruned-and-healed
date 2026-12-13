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

---

Built on Deep-ML.
