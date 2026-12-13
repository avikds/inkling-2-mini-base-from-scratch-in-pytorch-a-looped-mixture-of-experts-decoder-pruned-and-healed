"""
Inkling 2 Mini Base from Scratch in PyTorch: A Looped Mixture-of-Experts Decoder, Pruned and Healed

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - SparseMoE
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class SparseMoE(nn.Module):
    """
    Sparse Mixture-of-Experts (MoE) feed-forward layer.

    Each token is routed to its top_k experts using a learned router.
    Only the selected experts process the token, and their outputs are
    combined using softmax-normalized routing weights.

    Input:
        x: Float tensor of shape (..., d).

    Returns:
        out: Tensor of shape (..., d), containing the weighted
             combination of the selected experts' outputs.
        chosen: Long tensor of shape (..., top_k), containing the
                selected expert indices in descending score order.
    """

    def __init__(self, d, n_experts, top_k, d_hidden):
        """
        Initialize the sparse mixture-of-experts layer.

        Args:
            d (int): Input and output feature dimension.
            n_experts (int): Total number of available experts.
            top_k (int): Number of experts selected for each token.
            d_hidden (int): Hidden dimension of each expert network.
        """
        super().__init__()

        if d <= 0 or n_experts <= 0 or d_hidden <= 0:
            raise ValueError("Dimensions and number of experts must be positive.")

        if not 1 <= top_k <= n_experts:
            raise ValueError("top_k must be between 1 and n_experts.")

        self.n_experts = n_experts
        self.top_k = top_k

        # Router assigns a score to every expert for each token.
        self.router = nn.Linear(d, n_experts, bias=False)

        # Expert input projection matrices.
        self.w_in = nn.Parameter(
            torch.randn(n_experts, d_hidden, d) / math.sqrt(d)
        )

        # Expert output projection matrices.
        self.w_out = nn.Parameter(
            0.5 * torch.randn(n_experts, d, d_hidden) / math.sqrt(d_hidden)
        )

        # Optional transformation applied to expert weights.
        # This will be used later for the 4-bit forward pass.
        self.weight_fn = None

    def forward(self, x):
        """
        Route tokens to their top_k experts and combine expert outputs.

        Each expert is evaluated only on the tokens assigned to it.

        Args:
            x (torch.Tensor): Input tensor of shape (..., d).

        Returns:
            tuple:
                out (torch.Tensor): Output tensor of shape (..., d).
                chosen (torch.Tensor): Selected expert indices of
                                        shape (..., top_k).
        """
        if x.ndim < 1 or x.shape[-1] != self.router.in_features:
            raise ValueError(
                f"Expected input with last dimension "
                f"{self.router.in_features}, got shape {tuple(x.shape)}."
            )

        # Flatten all leading dimensions so that each row represents
        # one token.
        original_shape = x.shape
        x_flat = x.reshape(-1, original_shape[-1])

        # 1. Compute routing scores for every token and every expert.
        scores = self.router(x_flat)

        # Select the top_k experts for each token.
        # The selected indices are ordered from highest to lowest score.
        top_scores, chosen = torch.topk(
            scores,
            k=self.top_k,
            dim=-1
        )

        # 2. Normalize the selected routing scores.
        # Gates sum to 1 across the selected experts for each token.
        gates = F.softmax(top_scores, dim=-1)

        # Initialize the output accumulator.
        out = torch.zeros_like(x_flat)

        # Flattened input already has one row per token.
        # Each expert processes only the tokens assigned to it.
        for expert_idx in range(self.n_experts):

            # Find token indices and their corresponding top-k positions
            # for the current expert.
            token_indices, gate_indices = torch.where(
                chosen == expert_idx
            )

            # Skip experts that were not selected by any token.
            if token_indices.numel() == 0:
                continue

            # Gather only the tokens assigned to this expert.
            expert_input = x_flat.index_select(0, token_indices)

            # Retrieve this expert's projection matrices.
            w_in = self.w_in[expert_idx]
            w_out = self.w_out[expert_idx]

            # Apply the optional weight transformation when available.
            if self.weight_fn is not None:
                w_in = self.weight_fn(w_in)
                w_out = self.weight_fn(w_out)

            # 3. Compute the expert's feed-forward transformation:
            #
            # f_e(x) = W_out[e] @ ReLU(W_in[e] @ x)
            #
            # F.linear uses the transposed weight internally, so these
            # operations implement the same matrix transformations.
            hidden = F.relu(
                F.linear(expert_input, w_in)
            )

            expert_output = F.linear(
                hidden, w_out
            )

            # Retrieve the routing gates corresponding to the tokens
            # and their selected-expert positions.
            expert_gates = gates[
                token_indices, gate_indices
            ].unsqueeze(-1)

            # 4. Weight the expert outputs using their routing gates.
            weighted_output = expert_output * expert_gates

            # Accumulate the weighted outputs for the corresponding
            # tokens. A token can receive contributions from several
            # selected experts.
            out.index_add_(
                0,
                token_indices,
                weighted_output
            )

        # Restore the original leading dimensions of the input.
        out = out.reshape(*original_shape)

        chosen = chosen.reshape(
            *original_shape[:-1],
            self.top_k
        )

        return out, chosen

# Step 2 - CausalAttention
class CausalAttention(nn.Module):
    """
    Causal multi-head self-attention layer.

    Each position attends only to itself and earlier positions.
    Supports both global causal attention and local-window attention.

    Input:
        x: Tensor of shape (B, T, d).

    Returns:
        Tensor of shape (B, T, d).
    """

    def __init__(self, d, n_heads, window=None):
        """
        Initialize the causal multi-head attention layer.

        Args:
            d (int): Model embedding dimension.
            n_heads (int): Number of attention heads.
            window (int or None): Local attention window size.
                None enables global causal attention.
        """
        super().__init__()

        if d <= 0 or n_heads <= 0:
            raise ValueError("d and n_heads must be positive.")

        if d % n_heads != 0:
            raise ValueError("d must be divisible by n_heads.")

        if window is not None:
            if not isinstance(window, int) or isinstance(window, bool) or window <= 0:
                raise ValueError("window must be a positive integer or None.")

        self.n_heads = n_heads
        self.window = window

        # Separate linear projections for queries, keys, and values.
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)

        # Final projection after concatenating all attention heads.
        self.out = nn.Linear(d, d, bias=False)

    def allowed(self, T):
        """
        Construct the causal attention mask.

        A position i can attend to position j only when:
            1. j <= i (causal constraint).
            2. i - j < window (when local attention is enabled).

        Args:
            T (int): Sequence length.

        Returns:
            torch.Tensor: Boolean mask of shape (T, T).
                True indicates an allowed attention connection.
        """
        # Position indices: [0, 1, ..., T-1].
        positions = torch.arange(T)

        # Broadcasting creates row indices i and column indices j.
        i = positions[:, None]
        j = positions[None, :]

        # 1. Causal constraint: a position cannot attend to the future.
        mask = j <= i

        # 2. Apply the local attention window when specified.
        if self.window is not None:
            mask = mask & ((i - j) < self.window)

        return mask

    def forward(self, x):
        """
        Perform multi-head causal self-attention.

        Args:
            x (torch.Tensor): Input tensor of shape (B, T, d).

        Returns:
            torch.Tensor: Attention output of shape (B, T, d).
        """
        if x.ndim != 3:
            raise ValueError(
                "Expected input of shape (B, T, d)."
            )

        B, T, d = x.shape

        if d != self.q.in_features:
            raise ValueError(
                f"Expected embedding dimension {self.q.in_features}, got {d}."
            )

        # Dimension of each attention head.
        d_head = d // self.n_heads

        # 1. Project the input into queries, keys, and values.
        q = self.q(x)
        k = self.k(x)
        v = self.v(x)

        # Split the embedding dimension into multiple attention heads.
        # Shape: (B, T, n_heads, d_head).
        q = q.reshape(B, T, self.n_heads, d_head)
        k = k.reshape(B, T, self.n_heads, d_head)
        v = v.reshape(B, T, self.n_heads, d_head)

        # Move the head dimension before the sequence dimension.
        # Shape: (B, n_heads, T, d_head).
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # 2. Calculate scaled dot-product attention scores.
        # Shape: (B, n_heads, T, T).
        scores = torch.matmul(
            q,
            k.transpose(-2, -1)
        ) / math.sqrt(d_head)

        # Construct the causal/local attention mask.
        mask = self.allowed(T).to(device=scores.device)

        # Prevent attention to disallowed positions.
        # Negative infinity ensures their softmax probabilities are zero.
        scores = scores.masked_fill(
            ~mask,
            float("-inf")
        )

        # Normalize attention scores across the key positions.
        # Shape: (B, n_heads, T, T).
        attention_weights = torch.softmax(
            scores,
            dim=-1
        )

        # 3. Compute the weighted sum of the value vectors.
        # Shape: (B, n_heads, T, d_head).
        head_output = torch.matmul(
            attention_weights,
            v
        )

        # Move the sequence dimension back and concatenate all heads.
        # Shape: (B, T, n_heads, d_head).
        head_output = head_output.transpose(1, 2).contiguous()

        # Merge the attention heads back into the embedding dimension.
        # Shape: (B, T, d).
        combined = head_output.reshape(B, T, d)

        # Apply the final output projection.
        return self.out(combined)

# Step 3 - Block
def mix_sources(sources, scores):
    """
    Combine multiple source tensors using learned softmax weights.

    Each source receives a weight determined by the corresponding
    score. The weights are normalized to sum to 1.

    Args:
        sources (list[torch.Tensor]): List of n tensors, all having
            the same shape.
        scores (torch.Tensor): Tensor of shape (n,) containing the
            learnable scores for each source.

    Returns:
        torch.Tensor: Weighted sum of all source tensors.

    Raises:
        ValueError: If the number of sources differs from the number
            of scores, or if the inputs are empty or invalid.
    """
    # Ensure the number of sources matches the number of scores.
    if len(sources) != scores.numel():
        raise ValueError(
            "The number of sources must match the number of scores."
        )

    if len(sources) == 0:
        raise ValueError("At least one source is required.")

    if scores.ndim != 1:
        raise ValueError("scores must be a one-dimensional tensor.")

    # All source tensors must have identical shapes.
    source_shape = sources[0].shape

    if any(source.shape != source_shape for source in sources):
        raise ValueError("All source tensors must have the same shape.")

    # Compute normalized source weights.
    # The weights sum to 1 across all sources.
    weights = F.softmax(scores, dim=0)

    # Stack the source tensors along a new leading dimension.
    # Shape: (n, ...).
    stacked_sources = torch.stack(sources, dim=0)

    # Reshape weights for broadcasting across all tensor dimensions.
    # Shape: (n, 1, 1, ...).
    weight_shape = (len(sources),) + (1,) * (stacked_sources.ndim - 1)

    weights = weights.reshape(weight_shape)

    # Compute the weighted sum across the source dimension.
    return torch.sum(stacked_sources * weights, dim=0)


class Block(nn.Module):
    """
    One decoder block with learned attention residual mixing.

    The block constructs its input from a weighted combination of
    earlier block outputs rather than using a single running sum.

    Processing sequence:
        1. Mix the source tensors using learned softmax scores.
        2. Optionally add an external message.
        3. Apply LayerNorm followed by causal attention.
        4. Add the attention residual connection.
        5. Apply LayerNorm followed by sparse MoE.
        6. Add the MoE residual connection.

    Input:
        sources: List of tensors, each of shape (B, T, d).
        extra: Optional tensor of shape (B, T, d).

    Returns:
        h: Output tensor of shape (B, T, d).
        chosen: Selected expert indices of shape (B, T, top_k).
    """

    def __init__(
        self,
        d,
        n_heads,
        n_experts,
        top_k,
        d_hidden,
        n_sources,
        window=None
    ):
        """
        Initialize the decoder block.

        Args:
            d (int): Model embedding dimension.
            n_heads (int): Number of attention heads.
            n_experts (int): Number of MoE experts.
            top_k (int): Number of experts selected per token.
            d_hidden (int): Hidden dimension of each expert.
            n_sources (int): Number of earlier block outputs to mix.
            window (int or None): Local attention window. None enables
                global causal attention.
        """
        super().__init__()

        if n_sources <= 0:
            raise ValueError("n_sources must be positive.")

        # Learnable scores used to mix the earlier block outputs.
        # Initialized to zeros so that the initial mixing is uniform.
        self.scores = nn.Parameter(torch.zeros(n_sources))

        # First normalization layer, applied before attention.
        self.norm1 = nn.LayerNorm(d)

        # Causal multi-head self-attention.
        self.attn = CausalAttention(d, n_heads, window)

        # Second normalization layer, applied before the MoE.
        self.norm2 = nn.LayerNorm(d)

        # Sparse mixture-of-experts feed-forward layer.
        self.moe = SparseMoE(d, n_experts, top_k, d_hidden)

    def forward(self, sources, extra=None):
        """
        Execute the decoder block.

        Args:
            sources (list[torch.Tensor]): Earlier block outputs,
                each with shape (B, T, d).

            extra (torch.Tensor or None): Optional external message
                of shape (B, T, d), added after source mixing.

        Returns:
            tuple:
                h (torch.Tensor): Block output of shape (B, T, d).
                chosen (torch.Tensor): Selected expert indices of
                    shape (B, T, top_k).
        """
        # 1. Construct the block input by mixing earlier block outputs.
        u = mix_sources(sources, self.scores)

        # Add the optional external message.
        # The looped decoder will use this to pass information
        # from a previous iteration into the current iteration.
        if extra is not None:
            if extra.shape != u.shape:
                raise ValueError(
                    "extra must have the same shape as the mixed sources."
                )

            u = u + extra

        # 2. Apply pre-normalized causal attention.
        # Add the attention output through a residual connection.
        x = u + self.attn(self.norm1(u))

        # 3. Apply pre-normalized sparse mixture-of-experts.
        # The MoE returns both its output and selected expert indices.
        y, chosen = self.moe(self.norm2(x))

        # 4. Add the MoE output through the second residual connection.
        h = x + y

        return h, chosen

# Step 4 - MessageGate
class MessageGate(nn.Module):
    """
    Learned gate controlling information flow between loop iterations.

    The gate determines how much of the previous pass's message
    should replace the current block's original input.

    The gate is initialized to zero, ensuring that the initial
    correction is exactly zero.

    gain() = tanh(alpha)

    forward(base, message) =
        gain * (message - base)

    Input:
        base: Input tensor without loop communication.
        message: Output from the previous loop iteration.

    Returns:
        Correction tensor with the same shape as base and message.
    """

    def __init__(self):
        """Initialize the scalar gate parameter to zero."""
        super().__init__()

        # Learnable scalar parameter controlling the message strength.
        # Starting at zero ensures that the gate is initially closed.
        self.alpha = nn.Parameter(torch.zeros(()))

    def gain(self):
        """
        Compute the gate gain using the hyperbolic tangent.

        Returns:
            torch.Tensor: Scalar gate value between -1 and 1.
        """
        return torch.tanh(self.alpha)

    def forward(self, base, message):
        """
        Compute the correction contributed by the previous pass.

        Args:
            base (torch.Tensor): Original block input.
            message (torch.Tensor): Middle-block output from the
                previous loop iteration.

        Returns:
            torch.Tensor: Correction equal to
                gain * (message - base).
        """
        # Calculate the current gate strength.
        g = self.gain()

        # Compute the message correction.
        # When alpha = 0, g = 0 and the correction is exactly zero.
        correction = g * (message - base)

        return correction

# Step 5 - LoopedDecoder
class LoopedDecoder(nn.Module):
    """
    Decoder with a prelude, shared-weight looped blocks, and a coda.

    Architecture:
        - Prelude blocks execute once.
        - Middle blocks execute for multiple passes using shared weights.
        - Coda blocks execute once after the final loop pass.

    Every loop pass starts from the prelude outputs. The previous
    pass's final middle-block output is communicated to the first
    middle block through a learnable MessageGate.

    Input:
        tokens: Long tensor of shape (B, T).

    Returns:
        logits: Tensor of shape (B, T, vocab).

        When return_routes=True:
            (logits, routes), where routes contains (block_index, chosen)
            for every block application.
    """

    def __init__(
        self,
        vocab,
        d=64,
        n_heads=4,
        n_experts=12,
        top_k=2,
        d_hidden=32,
        layout=(1, 2, 1),
        passes=3,
        windows=(2, None, 2, None),
        max_len=64
    ):
        """
        Initialize the looped decoder.

        Args:
            vocab (int): Vocabulary size.
            d (int): Model embedding dimension.
            n_heads (int): Number of attention heads.
            n_experts (int): Number of experts per MoE layer.
            top_k (int): Number of selected experts per token.
            d_hidden (int): Hidden dimension of each expert.
            layout (tuple): Number of prelude, looped, and coda blocks.
            passes (int): Default number of loop iterations.
            windows (tuple): Attention window for each stored block.
                None indicates global causal attention.
            max_len (int): Maximum supported sequence length.
        """
        super().__init__()

        # Store the decoder architecture configuration.
        self.layout = tuple(layout)
        self.passes = passes

        if len(self.layout) != 3:
            raise ValueError(
                "layout must contain (n_prelude, n_loop, n_coda)."
            )

        if any(
            not isinstance(n, int) or isinstance(n, bool) or n < 0
            for n in self.layout
        ):
            raise ValueError(
                "All layout values must be non-negative integers."
            )

        if not isinstance(passes, int) or isinstance(passes, bool) or passes < 1:
            raise ValueError("passes must be a positive integer.")

        if len(windows) != sum(self.layout):
            raise ValueError(
                "The number of attention windows must match "
                "the total number of stored blocks."
            )

        # Token embedding and learned positional embedding.
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)

        # Create all decoder blocks.
        #
        # Block k receives k + 1 source tensors:
        #   - The initial token and position embeddings.
        #   - The outputs of all preceding stored blocks.
        #
        # Middle blocks are stored only once and reused across passes.
        self.blocks = nn.ModuleList([
            Block(
                d,
                n_heads,
                n_experts,
                top_k,
                d_hidden,
                n_sources=k + 1,
                window=windows[k]
            )
            for k in range(sum(self.layout))
        ])

        # Learned gate for communicating information between loop passes.
        self.gate = MessageGate()

        # Final normalization and vocabulary projection.
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, tokens, passes=None, return_routes=False):
        """
        Execute the looped decoder.

        Execution sequence:
            1. Token and positional embeddings.
            2. Prelude blocks, executed once.
            3. Middle blocks, executed for the requested passes.
            4. Coda blocks, executed once.
            5. Final normalization and vocabulary projection.

        Every loop pass starts from the same prelude outputs.
        The previous pass's message enters through the gate only
        at the first middle block.

        Args:
            tokens (torch.Tensor): Token IDs of shape (B, T).
            passes (int or None): Number of loop iterations.
                None uses self.passes.
            return_routes (bool): Whether to return expert routing
                information for every block application.

        Returns:
            torch.Tensor or tuple:
                logits: Tensor of shape (B, T, vocab).

                When return_routes=True:
                    (logits, routes)
        """
        if tokens.ndim != 2:
            raise ValueError("tokens must have shape (B, T).")

        B, T = tokens.shape

        if T > self.pos.num_embeddings:
            raise ValueError(
                f"Sequence length {T} exceeds maximum supported "
                f"length {self.pos.num_embeddings}."
            )

        # Use the constructor's default pass count unless overridden.
        n_passes = self.passes if passes is None else passes

        if (
            not isinstance(n_passes, int)
            or isinstance(n_passes, bool)
            or n_passes < 1
        ):
            raise ValueError("passes must be a positive integer.")

        n_prelude, n_loop, n_coda = self.layout

        # ---------------------------------------------------------
        # 1. Token and positional embeddings
        # ---------------------------------------------------------

        positions = torch.arange(T, device=tokens.device)

        h0 = self.tok(tokens) + self.pos(positions)

        # Keep a list of all available block outputs.
        # Every block reads these outputs as its sources.
        outs = [h0]

        # Record (block_index, chosen_experts) for every application.
        routes = []

        # ---------------------------------------------------------
        # 2. Prelude: execute each prelude block exactly once
        # ---------------------------------------------------------

        for k in range(n_prelude):

            h, chosen = self.blocks[k](outs)

            # Append the current block output to the source list.
            outs.append(h)

            # Record expert routing information.
            routes.append((k, chosen))

        # Preserve the outputs produced by the prelude.
        # Every loop pass starts from this same list.
        prelude_outs = outs.copy()

        # Message from the previous loop pass.
        message = None

        # ---------------------------------------------------------
        # 3. Loop: execute the shared middle blocks repeatedly
        # ---------------------------------------------------------

        for p in range(n_passes):

            # Reset the source list to the prelude outputs.
            # This prevents outputs from previous passes from
            # accumulating as ordinary block sources.
            outs = prelude_outs.copy()

            # Execute all middle blocks in their original order.
            for k in range(n_prelude, n_prelude + n_loop):

                block = self.blocks[k]

                extra = None

                # On passes after the first, communicate the
                # previous pass's message to the first loop block.
                if p > 0 and k == n_prelude:

                    # Compute the input this block would normally read.
                    base = mix_sources(outs, block.scores)

                    # Compute the gated message correction.
                    extra = self.gate(base, message)

                # Execute the block with its current sources.
                # Only the first loop block on later passes
                # receives the additional message correction.
                h, chosen = block(outs, extra=extra)

                # Append this pass's output.
                # Subsequent middle blocks can read it immediately.
                outs.append(h)

                # Record the block index and expert selections.
                routes.append((k, chosen))

            # The final output of the middle blocks is the message
            # that will be communicated during the next pass.
            if n_loop > 0:
                message = outs[-1]

        # At this point, outs contains the prelude outputs and
        # the outputs from the final loop pass.

        # ---------------------------------------------------------
        # 4. Coda: execute the remaining blocks exactly once
        # ---------------------------------------------------------

        coda_start = n_prelude + n_loop

        for k in range(coda_start, len(self.blocks)):

            h, chosen = self.blocks[k](outs)

            outs.append(h)

            routes.append((k, chosen))

        # ---------------------------------------------------------
        # 5. Final normalization and vocabulary projection
        # ---------------------------------------------------------

        last_output = outs[-1]

        logits = self.head(self.norm(last_output))

        # Return routing information when requested.
        if return_routes:
            return logits, routes

        return logits

    def count_layers(self, passes=None):
        """
        Calculate the number of stored blocks and block applications.

        Stored blocks are counted once, regardless of how many
        times the middle blocks execute.

        Args:
            passes (int or None): Number of loop iterations.
                None uses self.passes.

        Returns:
            tuple:
                (stored, applied)

                stored: Total number of distinct stored blocks.
                applied: Total number of block applications in one
                         forward pass.
        """
        n_passes = self.passes if passes is None else passes

        if (
            not isinstance(n_passes, int)
            or isinstance(n_passes, bool)
            or n_passes < 1
        ):
            raise ValueError("passes must be a positive integer.")

        n_prelude, n_loop, n_coda = self.layout

        # Number of distinct blocks stored in the model.
        stored = len(self.blocks)

        # Prelude and coda execute once.
        # Middle blocks execute once per loop pass.
        applied = (
            n_prelude
            + n_loop * n_passes
            + n_coda
        )

        return stored, applied

# Step 6 - train_lm
def lm_loss(logits, tokens, answer_pos=None, answer_weight=1.0):
    """
    Calculate the next-token language modeling loss.

    The loss consists of:
        1. Standard next-token cross-entropy over all sequence positions.
        2. An optional additional weighted cross-entropy over answer tokens.

    For a token at position p, its prediction is taken from logits at
    position p - 1, since the model predicts the next token.

    Args:
        logits (torch.Tensor): Model predictions of shape (B, T, V),
            where V is the vocabulary size.
        tokens (torch.Tensor): Ground-truth token IDs of shape (B, T).
        answer_pos (torch.Tensor or None): Optional long tensor of
            shape (B, Q), containing the positions of answer tokens.
        answer_weight (float): Weight assigned to the additional
            answer-token loss.

    Returns:
        torch.Tensor: Scalar combined loss.
    """
    if logits.ndim != 3 or tokens.ndim != 2:
        raise ValueError(
            "logits must have shape (B, T, V) and tokens must "
            "have shape (B, T)."
        )

    B, T, V = logits.shape

    if tokens.shape != (B, T):
        raise ValueError(
            "The batch size and sequence length of logits and "
            "tokens must match."
        )

    if T < 2:
        raise ValueError(
            "Sequence length must be at least 2 for next-token prediction."
        )

    # Ensure target tokens are on the same device as the model outputs.
    tokens = tokens.to(device=logits.device, dtype=torch.long)

    # ---------------------------------------------------------
    # 1. Standard next-token prediction loss
    # ---------------------------------------------------------

    # Logits at position i predict the token at position i + 1.
    predictions = logits[:, :-1, :]
    targets = tokens[:, 1:]

    # Flatten batch and sequence dimensions for cross-entropy.
    base_loss = F.cross_entropy(
        predictions.reshape(-1, V),
        targets.reshape(-1)
    )

    # ---------------------------------------------------------
    # 2. Additional answer-token loss
    # ---------------------------------------------------------

    if answer_pos is not None:

        if answer_pos.ndim != 2 or answer_pos.shape[0] != B:
            raise ValueError(
                "answer_pos must have shape (B, Q)."
            )

        # Ensure answer positions are valid integer indices.
        answer_pos = answer_pos.to(
            device=logits.device,
            dtype=torch.long
        )

        # Each answer position p must have a preceding prediction
        # position p - 1 within the sequence.
        if answer_pos.numel() > 0:
            if torch.any(answer_pos < 1) or torch.any(answer_pos >= T):
                raise ValueError(
                    "Answer positions must be between 1 and T - 1."
                )

            # Gather the predictions immediately before each answer.
            # Shape: (B, Q, V).
            answer_logits = logits[
                torch.arange(B, device=logits.device).unsqueeze(1),
                answer_pos - 1
            ]

            # Gather the corresponding ground-truth answer tokens.
            # Shape: (B, Q).
            answer_targets = tokens.gather(
                dim=1,
                index=answer_pos
            )

            # Calculate cross-entropy over answer tokens only.
            answer_loss = F.cross_entropy(
                answer_logits.reshape(-1, V),
                answer_targets.reshape(-1)
            )

            # Add the weighted answer loss to the base loss.
            loss = base_loss + answer_weight * answer_loss

        else:
            # No answer positions were provided.
            loss = base_loss

    else:
        # Without answer positions, use standard next-token loss.
        loss = base_loss

    return loss


def train_lm(
    model,
    steps,
    batch_size=64,
    lr=2e-3,
    answer_weight=1.0,
    passes=None,
    generator=None
):
    """
    Train a language model on freshly generated N-hop lookup batches.

    Training uses:
        - Adam optimizer.
        - Next-token language modeling loss.
        - Additional weighting for answer-token predictions.
        - An optional fixed number of loop passes.

    Args:
        model (nn.Module): The language model to train.
        steps (int): Number of optimization steps.
        batch_size (int): Number of examples per training batch.
        lr (float): Adam learning rate.
        answer_weight (float): Additional answer-token loss weight.
        passes (int or None): Number of decoder loop iterations.
            None uses the model's default pass count.
        generator (torch.Generator or None): Optional random generator
            used by lookup_batch for reproducible data generation.

    Returns:
        list[float]: Training losses, one Python float per step.
    """
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 0:
        raise ValueError("steps must be a non-negative integer.")

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    # Set the model to training mode.
    model.train()

    # Initialize the Adam optimizer.
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr
    )

    # Store one loss value per optimization step.
    losses = []

    # Determine the device on which the model parameters reside.
    device = next(model.parameters()).device

    # ---------------------------------------------------------
    # Training loop
    # ---------------------------------------------------------

    for step in range(steps):

        # 1. Generate a fresh batch of N-hop lookup examples.
        #
        # lookup_batch is provided by the project.
        # It returns:
        #   tokens:    input token sequences
        #   answer_pos: positions of answer tokens
        #   hops:       lookup depths for the generated examples
        tokens, answer_pos, hops = lookup_batch(
            batch_size,
            generator
        )

        # Move input tokens to the model's device.
        tokens = tokens.to(device=device, dtype=torch.long)

        # 2. Forward pass.
        # The model predicts the next token at every sequence position.
        logits = model(
            tokens,
            passes=passes
        )

        # 3. Calculate the combined language modeling loss.
        loss = lm_loss(
            logits,
            tokens,
            answer_pos,
            answer_weight
        )

        # 4. Clear gradients from the previous optimization step.
        optimizer.zero_grad()

        # 5. Backpropagate the loss.
        loss.backward()

        # 6. Update model parameters.
        optimizer.step()

        # Record the scalar loss as a standard Python float.
        losses.append(float(loss.detach().item()))

    return losses

# Step 7 - accuracy_by_hops
def accuracy_by_hops(model, batch, passes=None, max_hops=5):
    """
    Calculate answer accuracy grouped by the number of lookup hops.

    Predictions are taken from the logits immediately preceding
    each answer token.

    Questions are grouped into hop-count categories:
        - 1 to max_hops - 1: Exactly that many hops.
        - max_hops: max_hops or more hops.
        - "all": All questions combined.

    Empty categories return float("nan").

    Args:
        model (nn.Module): Language model to evaluate.
        batch (tuple): (tokens, answer_pos, hops), as returned
            by lookup_batch.
        passes (int or None): Number of loop iterations.
            None uses the model's default pass count.
        max_hops (int): Maximum hop category.

    Returns:
        dict: Python float accuracy values indexed by hop count
              and "all".
    """
    if not isinstance(max_hops, int) or isinstance(max_hops, bool) or max_hops < 1:
        raise ValueError("max_hops must be a positive integer.")

    # Unpack the lookup batch.
    tokens, answer_pos, hops = batch

    if tokens.ndim != 2:
        raise ValueError("tokens must have shape (B, T).")

    if answer_pos.ndim != 2 or hops.ndim != 2:
        raise ValueError("answer_pos and hops must have shape (B, Q).")

    if answer_pos.shape != hops.shape:
        raise ValueError("answer_pos and hops must have matching shapes.")

    if answer_pos.shape[0] != tokens.shape[0]:
        raise ValueError("Batch dimensions must match.")

    # Determine the model device.
    # Parameterless models are supported by falling back to their
    # buffers, or to the input tensor's device if no buffers exist.
    parameter = next(model.parameters(), None)

    if parameter is not None:
        device = parameter.device
    else:
        buffer = next(model.buffers(), None)
        device = buffer.device if buffer is not None else tokens.device

    # Move batch tensors to the model's device.
    tokens = tokens.to(device=device, dtype=torch.long)
    answer_pos = answer_pos.to(device=device, dtype=torch.long)
    hops = hops.to(device=device)

    # Switch to evaluation mode.
    model.eval()

    # Disable gradient computation during evaluation.
    with torch.no_grad():

        # Forward pass with the requested number of loop passes.
        logits = model(tokens, passes=passes)

        B, T, V = logits.shape

        if logits.device != device:
            raise ValueError("Model logits and input tensors must be on the same device.")

        if answer_pos.numel() > 0:
            if torch.any(answer_pos < 1) or torch.any(answer_pos >= T):
                raise ValueError(
                    "Answer positions must be between 1 and T - 1."
                )

        # 1. Obtain predictions from answer_pos - 1.
        batch_indices = torch.arange(
            B, device=device
        ).unsqueeze(1)

        answer_logits = logits[
            batch_indices,
            answer_pos - 1
        ]

        # 2. Predict the answer token using argmax.
        predictions = answer_logits.argmax(dim=-1)

        # Obtain the actual answer tokens.
        targets = tokens.gather(
            dim=1,
            index=answer_pos
        )

        # Determine which predictions are correct.
        correct = predictions.eq(targets)

        # Flatten correctness and hop-count tensors.
        correct = correct.reshape(-1)
        hops = hops.reshape(-1)

        # 3. Calculate accuracy for each hop category.
        results = {}

        for h in range(1, max_hops + 1):

            if h < max_hops:
                # Exact hop count for all categories except the last.
                mask = hops == h
            else:
                # The final category includes max_hops or more.
                mask = hops >= max_hops

            selected = correct[mask]

            if selected.numel() == 0:
                results[h] = float("nan")
            else:
                results[h] = float(selected.float().mean().item())

        # 4. Calculate overall accuracy.
        if correct.numel() == 0:
            results["all"] = float("nan")
        else:
            results["all"] = float(correct.float().mean().item())

    return results

# Step 8 - compare_loops
# Different looping configurations used for the comparison.
# Each entry contains (layout, passes).
LOOP_VARIANTS = {
    "middle": ((1, 2, 1), 3),
    "last": ((2, 2, 0), 3),
    "none": ((1, 2, 1), 1)
}


def training_compute(layout, passes, steps, tokens_per_step):
    """
    Calculate the total training compute.

    Compute is measured as the number of block applications
    multiplied by the number of tokens processed and training steps.

    Formula:
        (n_prelude + passes * n_loop + n_coda)
        * tokens_per_step * steps

    Args:
        layout (tuple): (n_prelude, n_loop, n_coda).
        passes (int): Number of loop iterations.
        steps (int): Number of training steps.
        tokens_per_step (int): Number of tokens processed per step.

    Returns:
        int: Total training compute.
    """
    n_prelude, n_loop, n_coda = layout

    # Calculate the number of block applications per token.
    applications = n_prelude + passes * n_loop + n_coda

    # Calculate total compute across all training steps.
    return applications * tokens_per_step * steps


def compare_loops(
    budget_steps,
    batch_size=64,
    eval_batch=None,
    seed=0,
    **model_args
):
    """
    Compare middle-loop, last-loop, and loop-free decoder variants
    under an equal training-compute budget.

    The compute budget is defined by training the middle-loop
    architecture for budget_steps.

    Each model is initialized using the same random seed.
    Each model also receives a reproducibly generated training
    sequence of lookup-task batches.

    Args:
        budget_steps (int): Reference number of training steps
            for the middle-loop configuration.
        batch_size (int): Training batch size.
        eval_batch (tuple or None): Optional evaluation batch in
            the format (tokens, answer_pos, hops). If None, a
            fixed evaluation batch of 1000 examples is generated.
        seed (int): Random seed for reproducibility.
        **model_args: Additional arguments passed to LoopedDecoder.

    Returns:
        dict: Results for each looping configuration.

        Each entry contains:
            layout: Decoder block layout.
            passes: Number of loop iterations.
            steps: Number of training steps performed.
            compute: Actual training compute.
            accuracy: Answer accuracy grouped by hop count.
            model: Trained decoder model.
    """

    # ---------------------------------------------------------
    # 1. Calculate the common training-compute budget.
    # ---------------------------------------------------------

    # Number of tokens processed in one training step.
    tokens_per_step = batch_size * SEQ_LEN

    # Use the middle-loop architecture as the reference budget.
    budget = training_compute(
        (1, 2, 1),
        3,
        budget_steps,
        tokens_per_step
    )

    # ---------------------------------------------------------
    # 2. Prepare a common evaluation batch.
    # ---------------------------------------------------------

    # All three models must be evaluated on identical examples
    # to make their accuracy comparisons meaningful.
    if eval_batch is None:
        eval_batch = lookup_batch(
            1000,
            torch.Generator().manual_seed(seed + 2)
        )

    # Dictionary containing the results of all three variants.
    report = {}

    # ---------------------------------------------------------
    # 3. Train each looping configuration.
    # ---------------------------------------------------------

    for name, (layout, passes) in LOOP_VARIANTS.items():

        # Reset the global random seed before model initialization.
        torch.manual_seed(seed)

        # Calculate the compute required for one training step
        # of this particular architecture.
        compute_per_step = training_compute(
            layout,
            passes,
            1,
            tokens_per_step
        )

        # Determine the number of steps available under the
        # common compute budget using integer division.
        steps = budget // compute_per_step

        # Build the decoder with the current architecture.
        model = LoopedDecoder(
            VOCAB,
            layout=layout,
            passes=passes,
            **model_args
        )

        # Train the model using a reproducible lookup-task generator.
        train_lm(
            model,
            steps,
            batch_size=batch_size,
            generator=torch.Generator().manual_seed(seed + 1)
        )

        # Calculate the actual training compute consumed.
        actual_compute = training_compute(
            layout,
            passes,
            steps,
            tokens_per_step
        )

        # -----------------------------------------------------
        # 4. Evaluate the trained model.
        # -----------------------------------------------------

        accuracy = accuracy_by_hops(
            model,
            eval_batch,
            passes=passes
        )

        # -----------------------------------------------------
        # 5. Store the results.
        # -----------------------------------------------------

        report[name] = {
            "layout": layout,
            "passes": passes,
            "steps": steps,
            "compute": actual_compute,
            "accuracy": accuracy,
            "model": model
        }

    return report

# Step 9 - expert_usage
def expert_usage(model, batches, passes=None):
    """
    Count how often each expert is selected in every decoder block.

    Every selected expert contributes one count, including all top_k
    choices for each token. Repeated applications of looped blocks
    are counted independently.

    Args:
        model (nn.Module): Trained LoopedDecoder model.
        batches (list): List of token tensors, each with shape (B, T).
        passes (int or None): Number of loop iterations.
            None uses the model's default pass count.

    Returns:
        torch.Tensor: Long tensor of shape (n_blocks, n_experts),
            containing the total selection count for each expert.
    """
    # Determine the number of stored decoder blocks.
    n_blocks = len(model.blocks)

    if n_blocks == 0:
        raise ValueError("The model must contain at least one decoder block.")

    # All MoE layers have the same number of experts.
    n_experts = model.blocks[0].moe.n_experts

    # Initialize expert usage counts.
    # CPU output provides a consistent count tensor regardless
    # of whether the model is running on CPU or GPU.
    usage = torch.zeros(
        n_blocks,
        n_experts,
        dtype=torch.long
    )

    # Determine the model's device.
    # Also support models without parameters or buffers.
    parameter = next(model.parameters(), None)

    if parameter is not None:
        device = parameter.device
    else:
        buffer = next(model.buffers(), None)
        device = buffer.device if buffer is not None else None

    # Switch the model to evaluation mode.
    model.eval()

    # Expert counting does not require gradient computation.
    with torch.no_grad():

        # Process every batch independently.
        for tokens in batches:

            if tokens.ndim != 2:
                raise ValueError("Each batch must have shape (B, T).")

            # Move tokens to the model's device.
            if device is not None:
                tokens = tokens.to(device=device)

            # Run the decoder and retrieve expert routing information.
            _, routes = model(
                tokens,
                passes=passes,
                return_routes=True
            )

            # Every route contains:
            #   k:      stored decoder block index.
            #   chosen: selected expert indices for that application.
            for k, chosen in routes:

                if not 0 <= k < n_blocks:
                    raise ValueError("Invalid decoder block index in routes.")

                # Flatten all token and top-k dimensions.
                # Every selected expert must contribute one count.
                expert_indices = chosen.detach().reshape(-1).to(
                    device="cpu",
                    dtype=torch.long
                )

                # Count occurrences of every expert in this application.
                counts = torch.bincount(
                    expert_indices,
                    minlength=n_experts
                )

                # Accumulate counts for the corresponding stored block.
                # Repeated loop applications accumulate in the same row.
                usage[k] += counts

    return usage

# Step 10 - prune_experts
import copy


def prune_experts(model, usage, keep):
    """
    Create a pruned copy of the model by retaining the most frequently
    selected experts in every SparseMoE layer.

    Experts are ranked by usage in descending order. When two experts
    have equal usage, the expert with the lower original index is
    preferred.

    The retained experts are stored in ascending order of their
    original indices.

    Args:
        model (nn.Module): Original trained LoopedDecoder.
        usage (torch.Tensor): Expert usage counts of shape
            (n_blocks, n_experts).
        keep (int): Number of experts to retain in each block.

    Returns:
        tuple:
            pruned (nn.Module): Deep-copied model containing only
                the retained experts.
            kept (torch.Tensor): Long tensor of shape
                (n_blocks, keep), containing the original indices
                of the retained experts in ascending order.

    Raises:
        ValueError: If keep is outside the valid range or usage
            has an incompatible shape.
    """

    # ---------------------------------------------------------
    # 1. Validate the pruning configuration.
    # ---------------------------------------------------------

    n_blocks = len(model.blocks)

    if n_blocks == 0:
        raise ValueError("The model must contain at least one block.")

    n_experts = model.blocks[0].moe.n_experts
    top_k = model.blocks[0].moe.top_k

    if not isinstance(keep, int) or isinstance(keep, bool):
        raise ValueError("keep must be an integer.")

    if not top_k <= keep <= n_experts:
        raise ValueError(
            f"keep must satisfy top_k <= keep <= n_experts "
            f"({top_k} <= keep <= {n_experts})."
        )

    if usage.ndim != 2 or usage.shape != (n_blocks, n_experts):
        raise ValueError(
            f"usage must have shape ({n_blocks}, {n_experts})."
        )

    # ---------------------------------------------------------
    # 2. Deep-copy the original model.
    # ---------------------------------------------------------

    # All pruning operations will be performed on this copy.
    # The original model and its parameters remain unchanged.
    pruned = copy.deepcopy(model)

    # Store the original indices of the retained experts.
    kept_indices = []

    # ---------------------------------------------------------
    # 3. Prune each decoder block independently.
    # ---------------------------------------------------------

    for k, block in enumerate(pruned.blocks):

        moe = block.moe

        if moe.n_experts != n_experts or moe.top_k != top_k:
            raise ValueError(
                "All MoE blocks must have consistent expert counts "
                "and top_k values."
            )

        # Retrieve this block's expert usage statistics.
        counts = usage[k].detach().cpu().tolist()

        # Rank experts by:
        #   1. Higher usage first.
        #   2. Lower original index first when usage is tied.
        ranked_experts = sorted(
            range(n_experts),
            key=lambda expert_idx: (-counts[expert_idx], expert_idx)
        )

        # Select the keep most frequently used experts.
        selected = ranked_experts[:keep]

        # Store surviving experts in ascending original-index order.
        selected.sort()

        kept_indices.append(selected)

        # Create an index tensor on the same device as the expert weights.
        indices = torch.tensor(
            selected,
            dtype=torch.long,
            device=moe.w_in.device
        )

        # -----------------------------------------------------
        # 4. Slice the expert parameters.
        # -----------------------------------------------------

        with torch.no_grad():

            # Retain the selected input projection matrices.
            # Original shape: (n_experts, d_hidden, d)
            # New shape:      (keep, d_hidden, d)
            moe.w_in = nn.Parameter(
                moe.w_in.index_select(0, indices).clone()
            )

            # Retain the selected output projection matrices.
            # Original shape: (n_experts, d, d_hidden)
            # New shape:      (keep, d, d_hidden)
            moe.w_out = nn.Parameter(
                moe.w_out.index_select(0, indices).clone()
            )

            # Retain the corresponding router weight rows.
            # Original shape: (n_experts, d)
            # New shape:      (keep, d)
            router_indices = indices.to(moe.router.weight.device)

            moe.router.weight = nn.Parameter(
                moe.router.weight.index_select(
                    0, router_indices
                ).clone()
            )

            # Handle router bias if one is present.
            if moe.router.bias is not None:
                bias_indices = indices.to(moe.router.bias.device)

                moe.router.bias = nn.Parameter(
                    moe.router.bias.index_select(
                        0, bias_indices
                    ).clone()
                )

        # -----------------------------------------------------
        # 5. Update the module metadata.
        # -----------------------------------------------------

        # The MoE layer must now describe the reduced expert count.
        moe.n_experts = keep

        # Update the router's output dimension accordingly.
        moe.router.out_features = keep

        # top_k intentionally remains unchanged.

    # ---------------------------------------------------------
    # 6. Construct the retained-expert index tensor.
    # ---------------------------------------------------------

    kept = torch.tensor(
        kept_indices,
        dtype=torch.long,
        device=usage.device
    )

    return pruned, kept

# Step 11 - distill_loss
def distill_loss(student_logits, teacher_logits, temperature=1.0):
    """
    Calculate temperature-scaled KL divergence between teacher
    and student next-token probability distributions.

    The teacher provides fixed target distributions, so gradients
    must not flow into teacher_logits.

    Args:
        student_logits (torch.Tensor): Student logits of shape (..., V).
        teacher_logits (torch.Tensor): Teacher logits of shape (..., V).
        temperature (float): Positive temperature for softening
            probability distributions.

    Returns:
        torch.Tensor: Scalar distillation loss.

    Formula:
        L = T^2 * mean(KL(p || q))

        p = softmax(teacher_logits / T)
        q = softmax(student_logits / T)
    """
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            "Student and teacher logits must have the same shape."
        )

    if temperature <= 0:
        raise ValueError("temperature must be greater than zero.")

    # Detach teacher logits to prevent gradient propagation.
    teacher_logits = teacher_logits.detach()

    # Calculate teacher log-probabilities.
    teacher_log_probs = F.log_softmax(
        teacher_logits / temperature,
        dim=-1
    )

    # Calculate teacher probabilities.
    teacher_probs = teacher_log_probs.exp()

    # Calculate student log-probabilities.
    student_log_probs = F.log_softmax(
        student_logits / temperature,
        dim=-1
    )

    # Calculate KL divergence:
    # KL(p || q) = sum(p * (log(p) - log(q))).
    #
    # Computing the difference directly in log space ensures
    # exactly zero divergence when student and teacher logits
    # are identical.
    kl_per_position = (
        teacher_probs *
        (teacher_log_probs - student_log_probs)
    ).sum(dim=-1)

    # Average over all positions.
    mean_kl = kl_per_position.mean()

    # Apply temperature-squared scaling.
    return (temperature ** 2) * mean_kl

# Step 12 - heal
def heal(
    student,
    teacher,
    steps,
    batch_size=64,
    lr=1e-3,
    temperature=2.0,
    generator=None
):
    """
    Heal a pruned student model by distilling knowledge from
    an unpruned teacher model.

    The teacher provides fixed next-token probability distributions.
    The student is trained to match these distributions using
    temperature-scaled KL divergence.

    Args:
        student (nn.Module): Pruned model to be trained.
        teacher (nn.Module): Original unpruned teacher model.
        steps (int): Number of optimization steps.
        batch_size (int): Number of lookup examples per step.
        lr (float): Adam learning rate.
        temperature (float): Distillation temperature.
        generator (torch.Generator or None): Optional generator
            for reproducible lookup-task data generation.

    Returns:
        list[float]: Distillation losses, one Python float per step.
    """
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 0:
        raise ValueError("steps must be a non-negative integer.")

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    if lr <= 0:
        raise ValueError("lr must be positive.")

    if temperature <= 0:
        raise ValueError("temperature must be positive.")

    # Put the student in training mode.
    student.train()

    # The teacher is a fixed target and must not be trained.
    teacher.eval()

    # Optimize only the student parameters.
    optimizer = torch.optim.Adam(
        student.parameters(),
        lr=lr
    )

    # Store one Python float per optimization step.
    losses = []

    # Determine the device used by the student model.
    parameter = next(student.parameters(), None)

    if parameter is not None:
        device = parameter.device
    else:
        buffer = next(student.buffers(), None)
        device = buffer.device if buffer is not None else None

    # ---------------------------------------------------------
    # Knowledge distillation training loop
    # ---------------------------------------------------------

    for step in range(steps):

        # 1. Generate a fresh lookup-task batch.
        #
        # answer_pos and hops are not used because the teacher's
        # probability distributions are the only training targets.
        tokens, answer_pos, hops = lookup_batch(
            batch_size,
            generator
        )

        # Move input tokens to the student's device.
        if device is not None:
            tokens = tokens.to(device=device, dtype=torch.long)

        # 2. Compute teacher predictions without tracking gradients.
        with torch.no_grad():
            teacher_logits = teacher(tokens)

        # 3. Compute student predictions with gradient tracking.
        student_logits = student(tokens)

        # 4. Calculate temperature-scaled distillation loss.
        loss = distill_loss(
            student_logits,
            teacher_logits,
            temperature=temperature
        )

        # 5. Clear gradients from the previous optimization step.
        optimizer.zero_grad()

        # 6. Backpropagate through the student only.
        loss.backward()

        # 7. Update the student parameters.
        optimizer.step()

        # Record the loss as a standard Python float.
        losses.append(float(loss.detach().item()))

    return losses


def recovery_ratio(before, pruned, healed):
    """
    Calculate the fraction of pruning-induced damage recovered
    through knowledge distillation.

    Formula:
        (pruned - healed) / (pruned - before)

    If pruning changed the measurement by less than 1e-12,
    return 1.0 because no meaningful damage was introduced.

    Args:
        before (float): Measurement before pruning.
        pruned (float): Measurement after pruning but before healing.
        healed (float): Measurement after healing.

    Returns:
        float: Recovery ratio.
    """
    # Convert measurements to Python floats.
    before = float(before)
    pruned = float(pruned)
    healed = float(healed)

    # Calculate the damage introduced by pruning.
    damage = pruned - before

    # Handle cases where pruning caused negligible change.
    if abs(damage) < 1e-12:
        return 1.0

    # Calculate the fraction of lost performance recovered.
    return float((pruned - healed) / damage)

# Step 13 - fp4_quantize
FP4_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def fp4_quantize(w, block=16):
    """
    Quantize a floating-point tensor using the illustrative FP4 grid.

    Each consecutive block of values along the last dimension shares
    one scaling factor.

    The scale of each block is:
        scale = max(abs(block_values)) / 6

    Each value is mapped to:
        sign(x) * nearest_FP4_value * scale

    Ties between FP4 grid values are rounded upward.

    Args:
        w (torch.Tensor): Floating-point weight tensor.
        block (int): Number of consecutive values sharing one scale.

    Returns:
        torch.Tensor: Quantized tensor with the same shape, dtype,
                      and device as the input.

    Raises:
        ValueError: If block is invalid or the last dimension is
                    not divisible by block.
        TypeError: If w is not a floating-point tensor.
    """
    if not isinstance(block, int) or isinstance(block, bool) or block <= 0:
        raise ValueError("block must be a positive integer.")

    if not isinstance(w, torch.Tensor) or w.ndim < 1:
        raise ValueError("w must be a tensor with at least one dimension.")

    if not w.is_floating_point():
        raise TypeError("w must be a floating-point tensor.")

    if w.shape[-1] % block != 0:
        raise ValueError(
            "The last dimension of w must be divisible by block."
        )

    # Use higher precision for stable scaling and nearest-grid selection.
    # The result is converted back to the original dtype at the end.
    work_dtype = (
        torch.float64 if w.dtype == torch.float64 else torch.float32
    )

    w_work = w.to(dtype=work_dtype)

    # Number of quantization blocks along the last dimension.
    n_blocks = w.shape[-1] // block

    # 1. Split the last dimension into consecutive blocks.
    #
    # Shape:
    # (..., n_blocks, block)
    grouped = w_work.reshape(
        *w.shape[:-1],
        n_blocks,
        block
    )

    # 2. Calculate the largest absolute magnitude in each block.
    #
    # Shape:
    # (..., n_blocks, 1)
    max_abs = grouped.abs().amax(
        dim=-1,
        keepdim=True
    )

    # One scaling factor per block.
    scale = max_abs / 6.0

    # Avoid division by zero for blocks containing only zeros.
    safe_scale = torch.where(
        scale > 0,
        scale,
        torch.ones_like(scale)
    )

    # Normalize absolute values relative to their block scales.
    normalized = grouped.abs() / safe_scale

    # Create the FP4 grid on the same device as the input.
    grid = torch.tensor(
        FP4_GRID,
        device=w.device,
        dtype=work_dtype
    )

    # Calculate midpoints between neighboring FP4 grid values.
    midpoints = (
        grid[:-1] + grid[1:]
    ) / 2.0

    # 3. Find the nearest grid entry.
    #
    # Using >= ensures that an exact midpoint tie selects
    # the larger grid value, as required.
    #
    # The resulting indices range from 0 to 7.
    grid_indices = (
        normalized.unsqueeze(-1) >= midpoints
    ).sum(dim=-1)

    # Retrieve the corresponding quantized magnitudes.
    quantized_magnitudes = grid[grid_indices]

    # Restore the original signs and apply the block scales.
    quantized = (
        torch.sign(grouped)
        * quantized_magnitudes
        * scale
    )

    # Restore the original tensor shape and dtype.
    return quantized.reshape(w.shape).to(dtype=w.dtype)


def fp4_ste(w, block=16):
    """
    Apply FP4 quantization during the forward pass using a
    straight-through estimator during backpropagation.

    Forward:
        Uses fp4_quantize(w, block).

    Backward:
        Treats the quantization operation as the identity function.

    Args:
        w (torch.Tensor): Floating-point weight tensor.
        block (int): Number of values per quantization block.

    Returns:
        torch.Tensor: Quantized forward-pass values with identity
                      gradients relative to w.
    """
    # Calculate the quantized forward-pass values.
    quantized = fp4_quantize(w, block)

    # Straight-through estimator:
    # The forward value is exactly quantized.
    # The backward gradient with respect to w is the identity.
    return quantized.detach() + (w - w.detach())


def set_fp4(model, on=True):
    """
    Enable or disable the FP4 forward pass for every expert layer
    in the decoder.

    When enabled:
        Each expert's input and output weights are passed through
        fp4_ste during the forward pass.

    When disabled:
        The original floating-point weights are used directly.

    The stored model parameters are never modified.

    Args:
        model (nn.Module): LoopedDecoder model.
        on (bool): True enables FP4 quantization; False disables it.
    """
    # Apply the quantization hook to every stored decoder block.
    for block in model.blocks:

        # SparseMoE.forward already supports this weight transformation.
        block.moe.weight_fn = fp4_ste if on else None

# Step 14 - sample_continuations
def sample_continuations(
    model,
    prompt,
    n_new,
    n_samples,
    temperature=1.0,
    generator=None
):
    """
    Generate multiple autoregressive continuations from a prompt.

    The model generates one token per sample at each iteration.
    Previously generated tokens are appended to the sequence and
    used as context for subsequent predictions.

    Args:
        model (nn.Module): Trained language model.
        prompt (torch.Tensor): One-dimensional tensor of prompt
            token IDs, with dtype torch.long.
        n_new (int): Number of new tokens to generate.
        n_samples (int): Number of independent continuations.
        temperature (float): Sampling temperature. Lower values
            make sampling more deterministic; higher values
            produce more varied distributions.
        generator (torch.Generator or None): Optional random
            generator for reproducible sampling.

    Returns:
        torch.Tensor: Long tensor of shape (n_samples, n_new),
            containing generated tokens without the original prompt.
    """
    # ---------------------------------------------------------
    # 1. Validate the inputs.
    # ---------------------------------------------------------

    if prompt.ndim != 1:
        raise ValueError("prompt must be a one-dimensional tensor.")

    if prompt.dtype != torch.long:
        raise ValueError("prompt must have dtype torch.long.")

    if not isinstance(n_new, int) or isinstance(n_new, bool) or n_new < 0:
        raise ValueError("n_new must be a non-negative integer.")

    if not isinstance(n_samples, int) or isinstance(n_samples, bool) or n_samples <= 0:
        raise ValueError("n_samples must be a positive integer.")

    if (
        not isinstance(temperature, (int, float))
        or isinstance(temperature, bool)
        or not math.isfinite(float(temperature))
        or temperature <= 0
    ):
        raise ValueError("temperature must be a finite positive number.")

    if n_new > 0 and prompt.numel() == 0:
        raise ValueError("prompt must not be empty when generating tokens.")

    # ---------------------------------------------------------
    # 2. Determine the model device.
    # ---------------------------------------------------------

    # Support both regular models and parameterless test models.
    parameter = next(model.parameters(), None)

    if parameter is not None:
        device = parameter.device
    else:
        buffer = next(model.buffers(), None)
        device = buffer.device if buffer is not None else prompt.device

    prompt = prompt.to(device=device)

    # ---------------------------------------------------------
    # 3. Prepare the input sequences.
    # ---------------------------------------------------------

    # Each sample starts with an independent copy of the prompt.
    #
    # Shape: (n_samples, len(prompt))
    tokens = prompt.unsqueeze(0).expand(
        n_samples, -1
    ).clone()

    # Put the model into evaluation mode.
    model.eval()

    # Store only the newly generated tokens.
    generated = []

    # Disable gradient computation during generation.
    with torch.no_grad():

        # -----------------------------------------------------
        # 4. Autoregressive generation.
        # -----------------------------------------------------

        for _ in range(n_new):

            # Compute next-token predictions for every sequence.
            logits = model(tokens)

            # Extract logits at the final sequence position.
            # Shape: (n_samples, vocab)
            next_logits = logits[:, -1, :]

            # Apply temperature scaling.
            next_logits = next_logits / temperature

            # Convert logits into sampling probabilities.
            probs = F.softmax(
                next_logits,
                dim=-1
            )

            # Sample exactly one token independently for each row.
            # Shape: (n_samples, 1)
            next_token = torch.multinomial(
                probs,
                num_samples=1,
                generator=generator
            )

            # Append the sampled token to the complete sequences.
            tokens = torch.cat(
                [tokens, next_token],
                dim=1
            )

            # Keep the generated token separately.
            generated.append(next_token)

    # ---------------------------------------------------------
    # 5. Return only the generated continuations.
    # ---------------------------------------------------------

    if n_new == 0:
        return torch.empty(
            (n_samples, 0),
            dtype=torch.long,
            device=device
        )

    # Concatenate all generated token columns.
    # Shape: (n_samples, n_new)
    samples = torch.cat(
        generated,
        dim=1
    )

    return samples


def distinct_share(samples):
    """
    Calculate the proportion of unique generated continuations.

    Two continuations are considered identical when every token
    in their corresponding rows matches.

    Args:
        samples (torch.Tensor): Long tensor of shape (n, L),
            containing generated continuations.

    Returns:
        float: Number of unique rows divided by the total
            number of generated samples.

        Returns NaN when there are no samples.
    """
    if not isinstance(samples, torch.Tensor) or samples.ndim != 2:
        raise ValueError(
            "samples must be a two-dimensional tensor of shape (n, L)."
        )

    n = samples.shape[0]

    # Handle an empty collection of samples.
    if n == 0:
        return float("nan")

    # Count the number of distinct continuation rows.
    n_unique = torch.unique(
        samples,
        dim=0
    ).shape[0]

    # Return the unique-sample proportion as a Python float.
    return float(n_unique / n)

