import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.ndimage import distance_transform_edt as distance
from skimage import segmentation as skimage_seg
from skimage.morphology import dilation, disk


def sdf_loss(pred, sdf):
    # pred = pred * 2
    criterion = nn.MSELoss()
    return criterion(pred, sdf)


def sdt_loss(
    pred_sdt_logits,
    target_sdt_q,
    reduction="mean",
    ignore_index=-100,
    weight=None,
    label_smoothing=0.0,
):
    if ignore_index is None:
        criterion = nn.CrossEntropyLoss(
            weight=weight, reduction=reduction, label_smoothing=label_smoothing
        )
    else:
        criterion = nn.CrossEntropyLoss(
            weight=weight,
            reduction=reduction,
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
        )
    return criterion(pred_sdt_logits, target_sdt_q)


def identify_axis(shape):
    # Three dimensional
    if len(shape) == 5:
        return [2, 3, 4]
    # Two dimensional
    elif len(shape) == 4:
        return [2, 3]
    # Exception - Unknown
    else:
        raise ValueError("Metric: Shape of tensor is neither 2D or 3D.")


def to_onehot(y_pred, y_true):
    shp_x = y_pred.shape
    shp_y = y_true.shape
    with torch.no_grad():
        if len(shp_x) != len(shp_y):
            y_true = y_true.view((shp_y[0], 1, *shp_y[1:]))

        if all([i == j for i, j in zip(y_pred.shape, y_true.shape)]):
            y_onehot = y_true
        else:
            y_true = y_true.long()
            y_onehot = torch.zeros(shp_x, device=y_pred.device)
            y_onehot.scatter_(1, y_true, 1)
    return y_onehot


def sum_tensor(inp, axes, keepdim=False):
    axes = np.unique(axes).astype(int)
    if keepdim:
        for ax in axes:
            inp = inp.sum(int(ax), keepdim=True)
    else:
        for ax in sorted(axes, reverse=True):
            inp = inp.sum(int(ax))
    return inp


def get_tp_fp_fn_tn(net_output, gt, axes=None, square=False, weight=None):
    if axes is None:
        axes = tuple(range(2, len(net_output.size())))

    y_onehot = to_onehot(net_output, gt)

    if weight is None:
        weight = 1
    tp = net_output * y_onehot * weight
    fp = net_output * (1 - y_onehot) * weight
    fn = (1 - net_output) * y_onehot * weight
    tn = (1 - net_output) * (1 - y_onehot) * weight
    if square:
        tp = tp**2
        fp = fp**2
        fn = fn**2
        tn = tn**2

    if len(axes) > 0:
        tp = sum_tensor(tp, axes, keepdim=False)
        fp = sum_tensor(fp, axes, keepdim=False)
        fn = sum_tensor(fn, axes, keepdim=False)
        tn = sum_tensor(tn, axes, keepdim=False)
    return tp, fp, fn, tn


def imbalance_diceLoss(y_pred, y_true, smooth=1e-8):
    # first convert y_true to one-hot format
    axis = identify_axis(y_pred.shape)
    y_pred = nn.Softmax(dim=1)(y_pred)
    tp, fp, fn, _ = get_tp_fp_fn_tn(y_pred, y_true, axis)
    intersection = 2 * tp + smooth
    union = 2 * tp + fp + fn + smooth
    dice = 1 - (intersection / union)
    return dice.mean()


class MultiTaskLoss(nn.Module):
    def __init__(self, gamma=0.4):
        super().__init__()
        self.sigma1 = nn.Parameter(torch.tensor(1.0, requires_grad=True))
        self.sigma2 = nn.Parameter(torch.tensor(1.0, requires_grad=True))
        self.sigma3 = nn.Parameter(torch.tensor(1.0, requires_grad=True))
        self.sigma4 = nn.Parameter(torch.tensor(1.0, requires_grad=True))
        self.gamma = gamma

    def forward(self, loss1, loss2, loss3, loss4):
        sigma1 = self.sigma1
        sigma2 = self.sigma2
        sigma3 = self.sigma3
        sigma4 = self.sigma4
        g = self.gamma

        loss = (
            torch.exp(-sigma1) * loss1
            + g * torch.exp(sigma1)
            + torch.exp(-sigma2) * loss2
            + g * torch.exp(sigma2)
            + torch.exp(-sigma3) * loss3
            + g * torch.exp(sigma3)
            + torch.exp(-sigma4) * loss4
            + g * torch.exp(sigma4)
        )
        return loss


class DWALoss(nn.Module):
    """
    Dynamic Weight Average (DWA) Loss.
    Weights tasks based on relative loss decrease rate.
    Reference: End-to-End Multi-Task Learning with Attention (Liu et al., 2019)

    w_k(t) = K * exp(r_k(t-1) / T) / sum(exp(r_j(t-1) / T))
    r_k(t) = L_k(t-1) / L_k(t-2)  # Loss ratio
    """
    def __init__(self, num_tasks=4, temperature=2.0):
        super().__init__()
        self.num_tasks = num_tasks
        self.temperature = temperature

        # (num_tasks, 2) for t-1 and t-2
        self.register_buffer("loss_history", torch.ones(num_tasks, 2))
        self.register_buffer("weights", torch.ones(num_tasks))
        self.iteration = 0

    def update_weights(self, losses):
        """Update weights based on loss ratios."""
        with torch.no_grad():
            current_losses = torch.tensor(
                losses,
                device=self.loss_history.device,
            )

            if torch.isnan(current_losses).any() or torch.isinf(current_losses).any():
                return

            # Shift history: t-2 <- t-1, t-1 <- current
            self.loss_history[:, 1] = self.loss_history[:, 0].clone()
            self.loss_history[:, 0] = current_losses

            self.iteration += 1

            if self.iteration >= 2:
                # Compute loss ratios r_k = L_k(t-1) / L_k(t-2)
                ratios = self.loss_history[:, 0] / (self.loss_history[:, 1] + 1e-6)

                # Clip ratios to prevent extreme values
                ratios = torch.clamp(ratios, 0.1, 10.0)

                # Compute softmax weights with temperature
                ratios_scaled = ratios / self.temperature
                ratios_scaled = ratios_scaled - ratios_scaled.max()
                exp_ratios = torch.exp(ratios_scaled)
                self.weights = self.num_tasks * exp_ratios / (exp_ratios.sum() + 1e-8)

    def forward(self, loss1, loss2, loss3, loss4):
        losses = [loss1, loss2, loss3, loss4]

        # Update weights for next iteration
        self.update_weights(losses)

        # Weighted sum of losses (detach weights to avoid gradient issues)
        loss = (
            self.weights[0].detach() * loss1
            + self.weights[1].detach() * loss2
            + self.weights[2].detach() * loss3
            + self.weights[3].detach() * loss4
        )
        return loss

    def get_weights(self):
        return self.weights.clone()


class EqualWeightLoss(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, loss1, loss2, loss3, loss4):
        loss = loss1 + loss2 + loss3 + loss4
        return loss


class RelativeLossBasedLoss(nn.Module):
    """
    1. Track loss history L_i(t) for each task i
    2. Compute relative loss change: z_i(t) = (L_i(t) - L_i(0)) / L_i(0)
    3. Update weights: w_i = exp(gamma * z_i)
    4. Normalize: sum(w_i) = num_tasks
    """

    def __init__(self, num_tasks=4, gamma=0.025, min_losses_init=10):
        super().__init__()
        self.num_tasks = num_tasks
        self.gamma = gamma
        # Warmup iterations
        self.min_losses_init = min_losses_init

        # Loss history tracking
        self.register_buffer("initial_losses", torch.zeros(num_tasks))
        self.register_buffer("prev_losses", torch.zeros(num_tasks))
        self.register_buffer("weights", torch.ones(num_tasks))
        self.register_buffer("z_scores", torch.zeros(num_tasks))

        self.iteration = 0
        self.initialized = False

    def update_weights(self, losses):
        """Update task weights based on relative loss changes."""
        with torch.no_grad():
            current_losses = torch.tensor(
                losses,
                device=self.weights.device,
            )

            # Initialize on first iteration
            if not self.initialized:
                self.initial_losses = current_losses.clone()
                self.prev_losses = current_losses.clone()
                self.initialized = True
                return

            self.iteration += 1

            # Warmup phase: equal weighting
            if self.iteration < self.min_losses_init:
                self.prev_losses = current_losses.clone()
                return

            # Compute relative loss changes z_i = (L_i(t) - L_i(0)) / L_i(0)
            self.z_scores = (current_losses - self.initial_losses) / (
                self.initial_losses + 1e-8
            )

            # Update weights: w_i ~ exp(gamma * z_i)
            exp_scores = torch.exp(self.gamma * self.z_scores)

            # Normalize to sum to num_tasks
            self.weights = self.num_tasks * exp_scores / (exp_scores.sum() + 1e-8)

            # Clamp weights to prevent extreme values
            self.weights = torch.clamp(self.weights, 0.1, 10.0)

            # Update previous losses
            self.prev_losses = current_losses.clone()

    def forward(self, loss1, loss2, loss3, loss4):
        losses = [loss1, loss2, loss3, loss4]

        # Update weights based on loss changes
        self.update_weights(losses)
        loss = (
            self.weights[0].detach() * loss1
            + self.weights[1].detach() * loss2
            + self.weights[2].detach() * loss3
            + self.weights[3].detach() * loss4
        )
        return loss

    def get_weights(self):
        """Return current weights for logging."""
        return self.weights.clone()

    def get_z_scores(self):
        """Return relative loss changes for monitoring."""
        return self.z_scores.clone()


class FAMOLoss(nn.Module):
    """
    FAMO: Fast Adaptive Multitask Optimization (NeurIPS 2023)

    Official implementation from: https://github.com/Cranial-XIX/FAMO
    Reference: Liu et al. "FAMO: Fast Adaptive Multitask Optimization" (NeurIPS 2023)

    1. Compute weighted loss: L = Σ log(L_i - L_min) * softmax(w_i) / c
    2. Backprop through model parameters
    3. Update weight logits based on loss improvement via gradient descent

    Hyperparameters:
    - gamma: Adam weight decay (default: 1e-5, paper uses 1e-5)
    - w_lr: Learning rate for weight updates (default: 0.025)
    - max_norm: Gradient clipping threshold (default: 1.0)

    Usage Pattern:
    FAMO requires a two-step process:
    1. forward() or get_weighted_loss() - compute weighted loss
    2. update_weights() - update task weights after computing new losses
    """

    def __init__(self, num_tasks=4, gamma=1e-2, w_lr=0.025):
        super().__init__()
        self.num_tasks = num_tasks

        # Learnable weight logits
        self.w = nn.Parameter(torch.zeros(num_tasks))
        self.w_opt = torch.optim.Adam([self.w], lr=w_lr, weight_decay=gamma)

        self.register_buffer("min_losses", torch.ones(num_tasks) * -10.0)
        self.register_buffer("prev_losses", torch.zeros(num_tasks))

    def set_min_losses(self, losses):
        if isinstance(losses, list):
            losses = torch.tensor(losses, device=self.min_losses.device)
        self.min_losses = losses.detach().clone()

    def get_weighted_loss(self, losses):
        if isinstance(losses, list):
            losses = torch.stack(losses)

        # Store for weight update
        self.prev_losses = losses.detach().clone()

        z = F.softmax(self.w, dim=-1)
        D = losses - self.min_losses + 1e-8
        c_inv = (z / D).sum().detach()
        weighted_loss = (D.log() * z / c_inv).sum()

        info = {"weights": z.detach().clone(), "logits": self.w.detach().clone()}

        return weighted_loss, info

    def update_weights(self, curr_losses):
        if isinstance(curr_losses, list):
            curr_losses = torch.stack(
                [
                    (
                        l.detach()
                        if torch.is_tensor(l)
                        else torch.tensor(l, device=self.w.device)
                    )
                    for l in curr_losses
                ]
            )
        else:
            curr_losses = curr_losses.detach()

        prev_diff = torch.clamp(self.prev_losses - self.min_losses + 1e-8, min=1e-8)
        curr_diff = torch.clamp(curr_losses - self.min_losses + 1e-8, min=1e-8)
        delta = prev_diff.log() - curr_diff.log()

        # Compute gradient of softmax weights w.r.t. logits
        with torch.enable_grad():
            d = torch.autograd.grad(
                outputs=F.softmax(self.w, dim=-1),
                inputs=self.w,
                grad_outputs=delta.detach(),
            )[0]

        self.w_opt.zero_grad()
        self.w.grad = d
        self.w_opt.step()

    def forward(self, loss1, loss2, loss3, loss4, return_info=False):
        losses = torch.stack([loss1, loss2, loss3, loss4])

        weighted_loss, info = self.get_weighted_loss(losses)

        if return_info:
            return weighted_loss, info
        return weighted_loss

    def get_weights(self):
        with torch.no_grad():
            return F.softmax(self.w, dim=-1).clone()

    def get_logits(self):
        return self.w.detach().clone()

# Factory function to get loss by name
def get_loss_function(loss_type="kendall", **kwargs):
    loss_types = {
        "kendall": MultiTaskLoss,
        "dwa": DWALoss,
        "equal": EqualWeightLoss,
        "famo": FAMOLoss,
        "relative": RelativeLossBasedLoss,
    }

    if loss_type not in loss_types:
        raise ValueError(
            f"Unknown loss type: {loss_type}. Available: {list(loss_types.keys())}"
        )

    return loss_types[loss_type](**kwargs)