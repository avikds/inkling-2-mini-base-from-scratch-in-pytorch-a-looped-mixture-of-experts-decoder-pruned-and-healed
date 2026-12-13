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

