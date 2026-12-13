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

