import torch
import torch.nn as nn

from src.shape_assembly.models.encoder.layers.vnt_layers import VNTBatchNorm

EPS = 1e-6

def knn(x, k):
    inner = -2 * torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x ** 2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)

    idx = pairwise_distance.topk(k=k, dim=-1)[1]  # (batch_size, num_points, k)
    return idx

def get_graph_feature(x, k=20, idx=None, x_coord=None):
    batch_size = x.size(0)
    num_points = x.size(3)
    x = x.view(batch_size, -1, num_points) # [B, 3, P]
    if idx is None:
        if x_coord is None:  # dynamic knn graph
            idx = knn(x, k=k)
        else:  # fixed knn graph with input point coordinates
            idx = knn(x_coord, k=k)
    device = torch.device('cuda')

    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1) * num_points

    idx = idx + idx_base

    idx = idx.view(-1)

    _, num_dims, _ = x.size()
    num_dims = num_dims // 3

    x = x.transpose(2, 1).contiguous()
    feature = x.view(batch_size * num_points, -1)[idx, :]
    feature = feature.view(batch_size, num_points, k, num_dims, 3)
    x = x.view(batch_size, num_points, 1, num_dims, 3).repeat(1, 1, k, 1, 1)

    feature = torch.cat((feature, x), dim=3).permute(0, 3, 4, 1, 2).contiguous()

    return feature

def _orthonormal_cols(A: torch.Tensor) -> torch.Tensor:
    # Orthonormalize columns (QR reduced). Works with autograd.
    if A.numel() == 0:
        return A.new_zeros(A.shape[0], 0)
    Q, _ = torch.linalg.qr(A, mode="reduced")
    return Q


class RETILayer(nn.Module):
    """
    Enforces a right nullspace: W * v = 0 for v in span(Q).
    Modes:
      - fixed='ones'     -> nullspace span{1} (row-sum-zero)
      - fixed_tensor=... -> provide any fixed basis (m x k) ONCE inside init
      - learn_null_dim=k -> learn a k-dim nullspace (no external V_right)
    """
    def __init__(self, in_features, out_features,
                 fixed = None, # str
                 fixed_tensor = None, # tensor
                 learn_null_dim: int = 0,
                 bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # free weight
        self.W_free = nn.Parameter(torch.randn(out_features, in_features) * 0.02)
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

        # Configure Q (basis of the nullspace) source
        if fixed_tensor is not None:
            assert fixed_tensor.shape[0] == in_features
            Q_fixed = _orthonormal_cols(fixed_tensor)  # (m, k)
            self.register_buffer("Q_fixed", Q_fixed, persistent=False)
            self.learn_null_dim = 0
        elif fixed == "ones":
            v = torch.ones(in_features, 1)
            Q_fixed = _orthonormal_cols(v)  # (m, 1)
            self.register_buffer("Q_fixed", Q_fixed, persistent=False)
            self.learn_null_dim = 0
        else:
            # self.register_buffer("Q_fixed", torch.zeros(in_features, 0), persistent=False)
            self.register_buffer("Q_fixed", torch.zeros(out_features, 0), persistent=False)
            self.learn_null_dim = int(learn_null_dim)
            if self.learn_null_dim > 0:
                # self.R_raw = nn.Parameter(torch.randn(in_features, self.learn_null_dim))
                self.R_raw = nn.Parameter(torch.randn(out_features, self.learn_null_dim))

    def _projector(self):
        """
        Build P = I - Q Q^T (symmetric projector). If learning, Q from QR(R_raw).
        """
        # m = self.in_features
        m = self.out_features
        if self.learn_null_dim > 0:
            Q = _orthonormal_cols(self.R_raw)  # (m, k)
        else:
            Q = self.Q_fixed  # (m, k) maybe k=0

        if Q.numel() == 0:
            # No null constraint
            return torch.eye(m, device=self.W_free.device, dtype=self.W_free.dtype)
        return torch.eye(m, device=Q.device, dtype=Q.dtype) - Q @ Q.transpose(0, 1)

    def weight(self):
        # Constrained weight: W = W_free * P  (right null: W V = 0)
        P = self._projector()
        return self.W_free @ P

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, in_features) or (..., in_features)
        """
        W = self.weight()                                       # (out, in)
        # y = x @ W.transpose(0, 1)
        x_out = torch.matmul(x.transpose(1, -1), W.t()).transpose(1, -1)
        # if self.bias is not None:
        #     y = y + self.bias
        return x_out


class RETILeakyReLU(nn.Module):
    def __init__(self, in_channels, out_channels, dim=5, learn_null_dim=0, share_nonlinearity=False, negative_slope=0.2,
                 use_batchnorm=True, which_norm_VNT='softmax'):
        super(RETILeakyReLU, self).__init__()
        self.dim = dim
        self.negative_slope = negative_slope

        self.map_to_feat = RETILayer(in_channels, out_channels, learn_null_dim=learn_null_dim)

        self.use_batchnorm = use_batchnorm
        if use_batchnorm == True:
            self.batchnorm = VNTBatchNorm(out_channels, dim=dim)

        if share_nonlinearity == True:
            self.map_to_dir = RETILayer(in_channels, 1)
        else:
            self.map_to_dir = RETILayer(in_channels, out_channels)

        self.map_to_src = RETILayer(in_channels, 1)

    def forward(self, x):
        '''
        x: point features of shape [B, N_feat, 3, N_samples, ...]
        '''
        # Linear
        p = self.map_to_feat(x)
        # BatchNorm
        if self.use_batchnorm == True:
            p = self.batchnorm(p)
        # LeakyReLU
        d = self.map_to_dir(x)
        # dotprod = (p * d).sum(2, keepdims=True)
        # mask = (dotprod >= 0).float()
        # d_norm_sq = (d * d).sum(2, keepdims=True)
        # x_out = self.negative_slope * p + (1 - self.negative_slope) * (
        #             mask * p + (1 - mask) * (p - (dotprod / (d_norm_sq + EPS)) * d))
        # return x_out
        o = self.map_to_src(x)
        d = d - o
        dotprod = ((p - o) * d).sum(2, keepdims=True)
        mask = (dotprod >= 0).float()
        d_norm_sq = (d * d).sum(2, keepdims=True)
        x_out = self.negative_slope * p + (1 - self.negative_slope) * (
                    mask * p + (1 - mask) * (p - (dotprod / (d_norm_sq + EPS)) * d))
        return x_out
