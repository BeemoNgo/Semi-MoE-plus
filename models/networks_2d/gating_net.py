import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init


def init_weights(net, init_type="normal", gain=0.02):
    def init_func(m):
        classname = m.__class__.__name__
        if hasattr(m, "weight") and (
            classname.find("Conv") != -1 or classname.find("Linear") != -1
        ):
            if init_type == "normal":
                init.normal_(m.weight.data, 0.0, gain)
            elif init_type == "xavier":
                init.xavier_normal_(m.weight.data, gain=gain)
            elif init_type == "kaiming":
                init.kaiming_normal_(m.weight.data, a=0, mode="fan_in")
            elif init_type == "orthogonal":
                init.orthogonal_(m.weight.data, gain=gain)
            else:
                raise NotImplementedError(
                    "initialization method [%s] is not implemented" % init_type
                )
            if hasattr(m, "bias") and m.bias is not None:
                init.constant_(m.bias.data, 0.0)
        elif classname.find("BatchNorm2d") != -1:
            init.normal_(m.weight.data, 1.0, gain)
            init.constant_(m.bias.data, 0.0)

    print("initialize network with %s" % init_type)
    net.apply(init_func)


class OutputHead(nn.Module):
    def __init__(self, input_channels, output_channels):
        super(OutputHead, self).__init__()
        self.conv1 = nn.Conv2d(input_channels, output_channels, kernel_size=1)

    def forward(self, x):
        return self.conv1(x)


class GatingModule_2(nn.Module):
    """
    Spatial (pixel-wise) gating for E experts.

    Input:
        x: [B, C, H, W], where C = num_experts * feat_per_expert (e.g. 4 * 64)

    Output:
        prob: [B, num_experts, 1, H, W]
              (softmax over experts at each spatial location)
    """

    def __init__(self, in_channel=64 * 3, feat_per_expert=64, hidden_channels=64):
        super().__init__()
        self.in_channel = in_channel
        self.feat_per_expert = feat_per_expert
        self.num_experts = in_channel // feat_per_expert

        # 1x1 conv to mix all expert channels and compress
        self.conv1 = nn.Conv2d(in_channel, hidden_channels, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)

        # 1x1 conv to output per-expert logits at each pixel
        self.conv_attn = nn.Conv2d(hidden_channels, self.num_experts, kernel_size=1)

        self.dropout = nn.Dropout(p=0.1)

    def forward(self, x):
        """
        x: [B, C, H, W]
        returns:
            prob: [B, num_experts, 1, H, W]
        """
        B, C, H, W = x.shape

        h = self.conv1(x)  # [B, hidden_channels, H, W]
        h = self.relu(h)
        h = self.dropout(h)

        logits = self.conv_attn(h)  # [B, num_experts, H, W]
        prob = F.softmax(logits, dim=1)  # softmax over experts

        # add singleton channel dimension to broadcast with expert feats [B,E,64,H,W]
        prob = prob.unsqueeze(2)  # [B, num_experts, 1, H, W]

        return prob


class MultiGatingNetwork_2(nn.Module):
    """
    Multi-gate pseudo-labeling with E experts (default 4).
    Input features: concatenated expert features -> (B, 64*E, H, W)
    Outputs: gated predictions for Seg (2ch), SDF (1ch), BND (2ch), SAM (1ch)
    """

    def __init__(self, in_channels=64 * 3):
        super().__init__()
        self.in_channels = in_channels
        self.num_experts = in_channels // 64

        # Four separate gating modules (one per task)
        self.gating1 = GatingModule(in_channels)
        # self.gating2 = GatingModule(in_channels)
        self.gating3 = GatingModule(in_channels)
        self.gating_sam = GatingModule(in_channels)

        # Expert-output heads (take fused 64-channel feature)
        self.mask_head = OutputHead(64, 2)
        # self.sdf_head  = OutputHead(64, 1)
        self.bnd_head = OutputHead(64, 2)
        self.sam_head = OutputHead(64, 1)

    def forward(self, x):
        """
        x: [B, 64 * num_experts, H, W]
           interpreted as num_experts experts, each 64 channels.
        """
        B, C, H, W = x.shape
        assert C == self.in_channels
        # Spatial gating weights for each task
        w1 = self.gating1(x)  # [B, E, 1, H, W]
        # w2   = self.gating2(x)
        w3 = self.gating3(x)
        wsam = self.gating_sam(x)

        # Reshape expert feature tensor
        x_exp = x.view(B, self.num_experts, 64, H, W)  # [B, E, 64, H, W]

        # Pixel-wise expert fusion per task
        out1_f = (x_exp * w1).sum(dim=1)  # [B, 64, H, W]
        # out2_f    = (x_exp * w2).sum(dim=1)
        out3_f = (x_exp * w3).sum(dim=1)
        out_sam_f = (x_exp * wsam).sum(dim=1)

        # Task-specific heads
        out1 = self.mask_head(out1_f)  # segmentation logits (2ch)
        # out2    = self.sdf_head(out2_f)      # SDF (1ch)
        out3 = self.bnd_head(out3_f)  # boundary logits (2ch)
        out_sam = self.sam_head(out_sam_f)  # SAM-like map (1ch)

        return out1, out3, out_sam


class GatingModule(nn.Module):
    def __init__(self, in_channel=64 * 4):  # CHANGED: default to 4 experts (64*4)
        super().__init__()
        self.dim = in_channel
        self.linear1 = nn.Linear(self.dim, int(self.dim * 0.5))

        # Attention mechanism (unchanged)
        self.attention = nn.Linear(int(self.dim * 0.5), int(self.dim * 0.5))

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=0.1)
        # num_experts = in_channel // 64 (unchanged)
        self.linear2 = nn.Linear(int(self.dim * 0.5), in_channel // 64)

    def forward(self, x):
        # replace two-step mean with GAP (equivalent; minimal change)
        x = x.mean(dim=(2, 3))  # [B, C]

        x = self.linear1(x)
        x = self.relu(x)

        attention_scores = self.attention(x)
        attention_weights = F.softmax(attention_scores, dim=-1)
        x = x * attention_weights

        x = self.dropout(x)
        x = self.linear2(x)  # [B, num_experts]
        prob = F.softmax(x, dim=-1)

        prob = prob.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)  # [B, E, 1, 1, 1]
        return prob


class MultiGatingNetwork(nn.Module):
    """
    Input: concatenated expert features [B, C_concat, H, W]
    Outputs:
      - seg logits  [B, num_classes, H, W]
      - sdf map     [B, 1,           H, W]
      - bnd logits  [B, num_classes, H, W]
      - expert4 map [B, expert4_channels, H, W]
    """

    def __init__(self, in_channels=64 * 4, expert4_channels=1):
        super().__init__()
        self.in_channels = in_channels
        self.num_experts = in_channels // 64

        self.gating1 = GatingModule(in_channels)
        self.gating2 = GatingModule(in_channels)
        self.gating3 = GatingModule(in_channels)
        self.gating_expert4 = GatingModule(in_channels)

        self.mask_head = OutputHead(64, 2)
        self.sdf_head = OutputHead(64, 1)
        self.bnd_head = OutputHead(64, 2)
        self.expert4_head = OutputHead(64, expert4_channels)

    def forward(self, x):
        B, C, H, W = x.shape

        w1 = self.gating1(x)
        w2 = self.gating2(x)
        w3 = self.gating3(x)
        w_expert4 = self.gating_expert4(x)
        x = x.view(B, self.num_experts, 64, H, W)

        out1_f = (x * w1).sum(dim=1)
        out2_f = (x * w2).sum(dim=1)
        out3_f = (x * w3).sum(dim=1)
        out_expert4_f = (x * w_expert4).sum(dim=1)

        out1 = self.mask_head(out1_f)
        out2 = self.sdf_head(out2_f)
        out3 = self.bnd_head(out3_f)
        out_expert4 = self.expert4_head(out_expert4_f)

        return out1, out2, out3, out_expert4


class SpatialAwareGating(nn.Module):
    def __init__(self, in_channels=64 * 4, expert4_channels=1):
        super().__init__()
        self.in_channels = in_channels
        self.num_experts = in_channels // 64
        self.expert_dim = 64

        # Spatial gating convolutions - produce per-pixel expert weights
        self.spatial_gate_seg = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, self.num_experts, kernel_size=1),
            nn.Softmax(dim=1),
        )
        self.spatial_gate_sdf = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, self.num_experts, kernel_size=1),
            nn.Softmax(dim=1),
        )
        self.spatial_gate_bnd = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, self.num_experts, kernel_size=1),
            nn.Softmax(dim=1),
        )
        self.spatial_gate_expert4 = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, self.num_experts, kernel_size=1),
            nn.Softmax(dim=1),
        )

        # Output heads
        self.mask_head = OutputHead(64, 2)
        self.sdf_head = OutputHead(64, 1)
        self.bnd_head = OutputHead(64, 2)
        self.expert4_head = OutputHead(64, expert4_channels)

    def forward(self, x):
        B, C, H, W = x.shape

        # Reshape to (B, num_experts, 64, H, W)
        x_experts = x.view(B, self.num_experts, self.expert_dim, H, W)

        # Compute spatial gating weights (B, num_experts, 1, H, W)
        w_seg = self.spatial_gate_seg(x).unsqueeze(2)
        w_sdf = self.spatial_gate_sdf(x).unsqueeze(2)
        w_bnd = self.spatial_gate_bnd(x).unsqueeze(2)
        w_expert4 = self.spatial_gate_expert4(x).unsqueeze(2)

        # Weighted fusion with per-pixel weights (B, 64, H, W)
        out_seg_f = (x_experts * w_seg).sum(dim=1)
        out_sdf_f = (x_experts * w_sdf).sum(dim=1)
        out_bnd_f = (x_experts * w_bnd).sum(dim=1)
        out_expert4_f = (x_experts * w_expert4).sum(dim=1)

        out1 = self.mask_head(out_seg_f)
        out2 = self.sdf_head(out_sdf_f)
        out3 = self.bnd_head(out_bnd_f)
        out4 = self.expert4_head(out_expert4_f)

        return out1, out2, out3, out4


class SparseTopKGating(nn.Module):
    """
    Sparse Top-K Gating: Only top K experts contribute per sample.
    Uses straight-through estimator for gradient flow.
    """

    def __init__(self, in_channels=64 * 4, k=2, expert4_channels=1):
        super().__init__()
        self.in_channels = in_channels
        self.num_experts = in_channels // 64
        self.expert_dim = 64
        self.k = k  # Number of experts to select

        # Router networks for each task
        self.router_seg = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels, 64),
            nn.ReLU(),
            nn.Linear(64, self.num_experts),
        )
        self.router_sdf = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels, 64),
            nn.ReLU(),
            nn.Linear(64, self.num_experts),
        )
        self.router_bnd = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels, 64),
            nn.ReLU(),
            nn.Linear(64, self.num_experts),
        )
        self.router_expert4 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels, 64),
            nn.ReLU(),
            nn.Linear(64, self.num_experts),
        )

        self.mask_head = OutputHead(64, 2)
        self.sdf_head = OutputHead(64, 1)
        self.bnd_head = OutputHead(64, 2)
        self.expert4_head = OutputHead(64, expert4_channels)

    def _top_k_gating(self, logits):
        # Softmax for soft weights [B, num_experts]
        soft_weights = F.softmax(logits, dim=-1)

        # Get top-k indices
        _, top_k_indices = torch.topk(logits, self.k, dim=-1)

        # Create sparse mask
        mask = torch.zeros_like(logits)
        mask.scatter_(-1, top_k_indices, 1.0)

        # Straight-through: use mask in forward, soft_weights gradient in backward
        sparse_weights = mask * soft_weights
        sparse_weights = sparse_weights / (
            sparse_weights.sum(dim=-1, keepdim=True) + 1e-8
        )

        return sparse_weights

    def forward(self, x):
        B, C, H, W = x.shape

        # Reshape to (B, 4, 64, H, W)
        x_experts = x.view(B, self.num_experts, self.expert_dim, H, W)

        # Compute routing logits [B, num_experts] for each task
        logits_seg = self.router_seg(x)
        logits_sdf = self.router_sdf(x)
        logits_bnd = self.router_bnd(x)
        logits_expert4 = self.router_expert4(x)

        # Apply top-k gating
        w_seg = self._top_k_gating(logits_seg).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        w_sdf = self._top_k_gating(logits_sdf).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        w_bnd = self._top_k_gating(logits_bnd).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        w_expert4 = (
            self._top_k_gating(logits_expert4).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        )

        # Weighted fusion (sparse)
        out_seg_f = (x_experts * w_seg).sum(dim=1)
        out_sdf_f = (x_experts * w_sdf).sum(dim=1)
        out_bnd_f = (x_experts * w_bnd).sum(dim=1)
        out_expert4_f = (x_experts * w_expert4).sum(dim=1)

        # Task-specific predictions
        out1 = self.mask_head(out_seg_f)
        out2 = self.sdf_head(out_sdf_f)
        out3 = self.bnd_head(out_bnd_f)
        out4 = self.expert4_head(out_expert4_f)

        return out1, out2, out3, out4


def multi_gating_attention(in_channels, num_classes, expert4_channels):
    model = MultiGatingNetwork(
        in_channels=in_channels, expert4_channels=expert4_channels
    )
    init_weights(model, "kaiming")
    return model


def spatial_aware_gating(in_channels, num_classes, expert4_channels):
    model = SpatialAwareGating(
        in_channels=in_channels, expert4_channels=expert4_channels
    )
    init_weights(model, "kaiming")
    return model


def sparse_topk_gating(in_channels, num_classes, expert4_channels):
    model = SparseTopKGating(
        in_channels=in_channels, k=2, expert4_channels=expert4_channels
    )
    init_weights(model, "kaiming")
    return model