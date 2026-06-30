import torch
import torch.nn as nn
from src.shape_assembly.models.encoder.reti_vn_dgcnn import SOT_Encoder_v0
from src.shape_assembly.models.encoder.layers.reti_layers import get_graph_feature
from src.shape_assembly.models.encoder.layers.vn_layers import VNLinearLeakyReLU, VNStdFeature, VNMaxPool

def mean_pool(x, dim=-1, keepdim=False):
    return x.mean(dim=dim, keepdim=keepdim)

class FINet_EB(SOT_Encoder_v0):

    def __init__(self, feat_dim):
        super(FINet_EB, self).__init__(feat_dim=feat_dim)
        self.n_knn = 20
        num_part = feat_dim

        print("feat_dim is: ", feat_dim)

        pooling = 'mean'

        # self.global_conv1 = Global_VNTLinearLeakyReLU(1024, 1024 // 3)
        # self.global_conv2 = Global_VNTLinearLeakyReLU(1024 // 3, 1024 // 3)
        # self.global_conv3 = Global_VNTLinearLeakyReLU(341, 100)
        # self.global_conv4 = Global_VNTLinearLeakyReLU(100, 30)

        # self.se3_so3 = SE3ToSO3VNLinearLayer(30, 30)


        # self.vnt_conv1 = VNTLinearLeakyReLU(2, 64 // 3)
        # self.vnt_conv2 = VNTLinearLeakyReLU(64 // 3, 64 // 3)
        self.vnt_conv1 = VNLinearLeakyReLU(2, 64 // 3)
        self.vnt_conv2 = VNLinearLeakyReLU(64 // 3, 64 // 3)
        self.vnt_conv3 = VNLinearLeakyReLU(64 // 3 * 2, 64 // 3)
        self.vnt_conv4 = VNLinearLeakyReLU(64 // 3, 64 // 3)
        self.vnt_conv5 = VNLinearLeakyReLU(64 // 3 * 2, 64 // 3)
        self.vnt_VnInv = VNStdFeature(2 * feat_dim, dim=3, normalize_frame=False)


        self.vn_conv1 = VNLinearLeakyReLU(2, 64 // 3)
        self.vn_conv2 = VNLinearLeakyReLU(64 // 3, 64 // 3)
        self.vn_conv3 = VNLinearLeakyReLU(64 // 3 * 2, 64 // 3)
        self.vn_conv4 = VNLinearLeakyReLU(64 // 3, 64 // 3)
        self.vn_conv5 = VNLinearLeakyReLU(64 // 3 * 2, 64 // 3)
        self.vn_VnInv = VNStdFeature(2 * feat_dim, dim=3, normalize_frame=False)

        # VnInv를 대체하는 layer
        # self.se3_so3 = SE3ToSO3VNLinearLayer(2 * feat_dim, 2 * feat_dim) #

        if pooling == 'max':
            self.vnt_pool1 = VNMaxPool(64 // 3)
            self.vnt_pool2 = VNMaxPool(64 // 3)
            self.vnt_pool3 = VNMaxPool(64 // 3)
            self.vnt_pool4 = VNMaxPool(2 * feat_dim)

            self.vn_pool1 = VNMaxPool(64 // 3)
            self.vn_pool2 = VNMaxPool(64 // 3)
            self.vn_pool3 = VNMaxPool(64 // 3)
            self.vn_pool4 = VNMaxPool(2 * feat_dim)

        elif pooling == 'mean':
            self.pool1 = mean_pool
            self.pool2 = mean_pool
            self.pool3 = mean_pool
            self.pool4 = mean_pool


        self.vnt_conv6 = VNLinearLeakyReLU(64 // 3 * 3, feat_dim, dim=4, share_nonlinearity=True)
        self.vn_conv6 = VNLinearLeakyReLU(64 // 3 * 3, feat_dim, dim=4, share_nonlinearity=True)
        # self.vn_conv7 = VNLinearLeakyReLU(feat_dim, feat_dim, dim=4, share_nonlinearity=True)

        self.vnt_linear0 = nn.Linear(3, 2 * feat_dim)
        self.vn_linear0 = nn.Linear(3, 2 * feat_dim)

        # self.global_inv = CrossMHA2D(d_model=1024, num_heads=8, dropout_p=0.2)

    def forward(self, x, merge=False):
        # pdb.set_trace()
        # gt = torch.bmm(x.transpose(-1, -2), x) # [2B, 1024, 1024]
        batch_size = x.size(0) # [2B, 3, 1024]
        num_points = x.size(2)
        l = x[:, 0, 0:16].reshape(batch_size, 1, 16)

        x = x.unsqueeze(1) # (2*B, 1, 3, 1024)
        x = get_graph_feature(x, k=self.n_knn) # (32, 2, 3, 1024, 20)

        se3_equiv, se3_inv = self.forward_se3(x) # [batch, 1024, 3], [batch, 1024, 1024]
        so3_equiv, so3_inv = self.forward_so3(x) # [batch, 1024, 3], [batch, 1024, 1024]

        inv = so3_inv # + se3_inv # self.global_inv(se3_inv, so3_inv) # so3_inv # + se3_inv
        r_equiv = so3_equiv
        t_equiv = se3_equiv
        # if merge:
        #     t_equiv = se3_equiv - so3_equiv
        # else:
        #     t_equiv = se3_equiv - so3_equiv.detach()

        return t_equiv, r_equiv, inv