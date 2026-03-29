from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class STGNNBatch:
    """
    Container for one batch.

    Shapes
    ------
    x_hist: [B, T_in, N, F_x]
        Historical node features.
        Example: PM2.5, PM10, NO2, SO2, CO, O3, temperature, humidity, wind speed ...
        If PM2.5 is one of the columns, set pm25_index accordingly.

    edge_attr: [B, N, N, F_e] or [N, N, F_e]
        Edge features.
        Example: distance, bearing angle, altitude diff, wind alignment score, etc.

    adj: [N, N] or [B, N, N]
        Binary or weighted adjacency matrix.
        1 means edge exists, 0 means no edge.

    y: [B, T_out, N]
        Future PM2.5 targets.
    """
    x_hist: torch.Tensor
    edge_attr: torch.Tensor
    adj: torch.Tensor
    y: Optional[torch.Tensor] = None


class MLP(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SpatialAttentionMessagePassing(nn.Module):
    """
    Simplified attention-based graph message passing.

    For each directed edge j -> i:
      m_{j->i} = MLP([h_j, h_i, e_{j->i}])

    Then attention:
      q_i = W_q h_i
      k_{j->i} = W_k m_{j->i}
      v_{j->i} = W_v m_{j->i}

    alpha_{j->i} = softmax_j(q_i dot k_{j->i})
    agg_i = sum_j alpha_{j->i} * v_{j->i}

    output_i = agg_i + h_i   (residual)
    """

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        msg_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.msg_mlp = MLP(
            in_dim=2 * node_dim + edge_dim,
            hidden_dim=msg_dim,
            out_dim=msg_dim,
            dropout=dropout,
        )

        self.q_proj = nn.Linear(node_dim, msg_dim)
        self.k_proj = nn.Linear(msg_dim, msg_dim)
        self.v_proj = nn.Linear(msg_dim, msg_dim)

        self.out_proj = nn.Linear(msg_dim + node_dim, node_dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = msg_dim ** 0.5

    def forward(
        self,
        node_h: torch.Tensor,
        edge_attr: torch.Tensor,
        adj: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        node_h: [B, N, H]
        edge_attr: [B, N, N, E]
        adj: [B, N, N]

        Returns
        -------
        updated_h: [B, N, H]
        """
        B, N, H = node_h.shape
        _, _, _, E = edge_attr.shape

        # sender = j dimension, receiver = i dimension
        h_sender = node_h.unsqueeze(2).expand(B, N, N, H)   # [B, j, i, H]
        h_receiver = node_h.unsqueeze(1).expand(B, N, N, H) # [B, j, i, H]

        # message for each directed edge j -> i
        msg_input = torch.cat([h_sender, h_receiver, edge_attr], dim=-1)  # [B, N, N, 2H+E]
        messages = self.msg_mlp(msg_input)  # [B, N, N, M]

        # Attention
        q = self.q_proj(node_h)             # [B, N, M]
        k = self.k_proj(messages)           # [B, N, N, M]
        v = self.v_proj(messages)           # [B, N, N, M]

        # q_i dotted with k_{j->i}
        q_i = q.unsqueeze(1)                # [B, 1, i, M]
        attn_logits = (q_i * k).sum(dim=-1) / self.scale  # [B, j, i]

        # mask missing edges
        mask = (adj > 0)
        attn_logits = attn_logits.masked_fill(~mask, float("-inf"))

        # avoid all -inf if a node has no incoming edges
        no_incoming = (~mask).all(dim=1, keepdim=True)  # [B, 1, i]
        attn_logits = torch.where(no_incoming, torch.zeros_like(attn_logits), attn_logits)

        alpha = F.softmax(attn_logits, dim=1)  # softmax over senders j
        alpha = self.dropout(alpha)

        # weighted aggregation over sender dimension j
        agg = (alpha.unsqueeze(-1) * v).sum(dim=1)  # [B, i, M]

        out = torch.cat([node_h, agg], dim=-1)      # [B, N, H+M]
        out = self.out_proj(out)                    # [B, N, H]

        # residual
        return out + node_h


class STGNN_PM25(nn.Module):
    """
    Simplified spatial-temporal GNN for PM2.5 forecasting.

    Pipeline:
      node features at t
        -> node encoder
        -> graph attention message passing
        -> GRUCell over time
        -> PM2.5 decoder

    Supports:
      - one-step prediction
      - multi-step autoregressive rollout
    """

    def __init__(
        self,
        node_input_dim: int,
        edge_input_dim: int,
        hidden_dim: int = 64,
        msg_dim: int = 64,
        gru_hidden_dim: int = 64,
        pm25_index: int = 0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.node_input_dim = node_input_dim
        self.edge_input_dim = edge_input_dim
        self.hidden_dim = hidden_dim
        self.gru_hidden_dim = gru_hidden_dim
        self.pm25_index = pm25_index

        self.node_encoder = MLP(
            in_dim=node_input_dim,
            hidden_dim=hidden_dim,
            out_dim=hidden_dim,
            dropout=dropout,
        )

        self.graph_block = SpatialAttentionMessagePassing(
            node_dim=hidden_dim,
            edge_dim=edge_input_dim,
            msg_dim=msg_dim,
            dropout=dropout,
        )

        self.gru_cell = nn.GRUCell(
            input_size=hidden_dim,
            hidden_size=gru_hidden_dim,
        )

        self.temporal_to_spatial = nn.Linear(gru_hidden_dim, hidden_dim)
        self.pm25_head = nn.Sequential(
            nn.Linear(gru_hidden_dim, gru_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(gru_hidden_dim, 1),
        )

    @staticmethod
    def _expand_graph_tensors(
        edge_attr: torch.Tensor,
        adj: torch.Tensor,
        batch_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if edge_attr.dim() == 3:
            edge_attr = edge_attr.unsqueeze(0).expand(batch_size, -1, -1, -1)
        if adj.dim() == 2:
            adj = adj.unsqueeze(0).expand(batch_size, -1, -1)
        return edge_attr, adj

    def encode_step(
        self,
        x_t: torch.Tensor,
        edge_attr: torch.Tensor,
        adj: torch.Tensor,
        h_prev: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        One spatiotemporal step.

        Parameters
        ----------
        x_t: [B, N, F_x]
        edge_attr: [B, N, N, F_e]
        adj: [B, N, N]
        h_prev: [B, N, H_gru] or None

        Returns
        -------
        pm25_pred: [B, N]
        h_t: [B, N, H_gru]
        """
        B, N, _ = x_t.shape

        node_emb = self.node_encoder(x_t)              # [B, N, H]
        spatial_ctx = self.graph_block(node_emb, edge_attr, adj)  # [B, N, H]

        if h_prev is None:
            h_prev = torch.zeros(
                B, N, self.gru_hidden_dim,
                device=x_t.device,
                dtype=x_t.dtype,
            )

        # GRUCell expects 2D tensors, so flatten node dimension into batch
        spatial_flat = spatial_ctx.reshape(B * N, self.hidden_dim)
        h_prev_flat = h_prev.reshape(B * N, self.gru_hidden_dim)

        h_t_flat = self.gru_cell(spatial_flat, h_prev_flat)
        h_t = h_t_flat.view(B, N, self.gru_hidden_dim)

        pm25_pred = self.pm25_head(h_t).squeeze(-1)    # [B, N]
        return pm25_pred, h_t

    def forward(
        self,
        x_hist: torch.Tensor,
        edge_attr: torch.Tensor,
        adj: torch.Tensor,
        horizon: int = 1,
        teacher_forcing_ratio: float = 0.0,
        y_future: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x_hist: [B, T_in, N, F_x]
        edge_attr: [B, N, N, F_e] or [N, N, F_e]
        adj: [B, N, N] or [N, N]
        horizon: int
            Number of future PM2.5 steps to predict.
        teacher_forcing_ratio: float
            Only used if y_future is provided.
        y_future: [B, T_out, N]

        Returns
        -------
        preds: [B, horizon, N]
        """
        B, T_in, N, F_x = x_hist.shape
        edge_attr, adj = self._expand_graph_tensors(edge_attr, adj, B)

        h_t = None

        # Encode history sequentially
        for t in range(T_in):
            _, h_t = self.encode_step(
                x_t=x_hist[:, t],
                edge_attr=edge_attr,
                adj=adj,
                h_prev=h_t,
            )

        # Multi-step rollout
        preds = []
        current_x = x_hist[:, -1].clone()  # [B, N, F_x]

        for step in range(horizon):
            pm25_pred, h_t = self.encode_step(
                x_t=current_x,
                edge_attr=edge_attr,
                adj=adj,
                h_prev=h_t,
            )

            preds.append(pm25_pred)

            # autoregressive update:
            # replace PM2.5 feature in next input with predicted PM2.5
            next_x = current_x.clone()
            next_x[..., self.pm25_index] = pm25_pred

            # optional teacher forcing
            if y_future is not None and torch.rand(1).item() < teacher_forcing_ratio:
                next_x[..., self.pm25_index] = y_future[:, step]

            current_x = next_x

        return torch.stack(preds, dim=1)  # [B, horizon, N]


def masked_mae(pred: torch.Tensor, target: torch.Tensor, mask_value: Optional[float] = None) -> torch.Tensor:
    if mask_value is None:
        return torch.mean(torch.abs(pred - target))
    mask = target != mask_value
    return torch.abs(pred[mask] - target[mask]).mean()


def masked_rmse(pred: torch.Tensor, target: torch.Tensor, mask_value: Optional[float] = None) -> torch.Tensor:
    if mask_value is None:
        return torch.sqrt(torch.mean((pred - target) ** 2))
    mask = target != mask_value
    return torch.sqrt(((pred[mask] - target[mask]) ** 2).mean())


def build_fully_connected_graph_with_self_loops(
    num_nodes: int,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    return torch.ones(num_nodes, num_nodes, device=device, dtype=torch.bool)


def example_usage() -> None:
    """
    Minimal smoke test with fake data.
    """
    torch.manual_seed(42)

    B = 4           # batch size
    T_in = 24       # history length
    T_out = 6       # forecast horizon
    N = 8           # number of stations
    F_x = 10        # node features
    F_e = 3         # edge features

    x_hist = torch.randn(B, T_in, N, F_x)
    y_future = torch.randn(B, T_out, N)

    adj = build_fully_connected_graph_with_self_loops(N)
    edge_attr = torch.randn(N, N, F_e)

    model = STGNN_PM25(
        node_input_dim=F_x,
        edge_input_dim=F_e,
        hidden_dim=64,
        msg_dim=64,
        gru_hidden_dim=64,
        pm25_index=0,
        dropout=0.1,
    )

    preds = model(
        x_hist=x_hist,
        edge_attr=edge_attr,
        adj=adj,
        horizon=T_out,
        teacher_forcing_ratio=0.3,
        y_future=y_future,
    )

    print("preds shape:", preds.shape)  # [B, T_out, N]

    loss = masked_mae(preds, y_future)
    print("loss:", float(loss))


if __name__ == "__main__":
    example_usage()
