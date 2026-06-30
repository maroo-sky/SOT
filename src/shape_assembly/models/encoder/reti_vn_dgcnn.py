import torch
import torch.nn as nn

from src.shape_assembly.models.encoder.layers.vn_layers import VNStdFeature, VNMaxPool, VNLinearLeakyReLU
from src.shape_assembly.models.encoder.layers.vnt_layers import VNTLinearLeakyReLU, VNTStdFeature, VNTMaxPool
from src.shape_assembly.models.encoder.layers.reti_layers import RETILeakyReLU, get_graph_feature

def mean_pool(x, dim=-1, keepdim=False):
    return x.mean(dim=dim, keepdim=keepdim)

class SOT_Encoder_v0(nn.Module):

    def __init__(self, feat_dim):
        super(SOT_Encoder_v0, self).__init__()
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
        self.vnt_conv1 = VNTLinearLeakyReLU(2, 64 // 3)
        self.vnt_conv2 = VNTLinearLeakyReLU(64 // 3, 64 // 3)
        self.vnt_conv3 = VNTLinearLeakyReLU(64 // 3 * 2, 64 // 3)
        self.vnt_conv4 = VNTLinearLeakyReLU(64 // 3, 64 // 3)
        self.vnt_conv5 = VNTLinearLeakyReLU(64 // 3 * 2, 64 // 3)
        self.vnt_VnInv = VNTStdFeature(2 * feat_dim, dim=3, normalize_frame=False)


        self.vn_conv1 = RETILeakyReLU(2, 64 // 3)
        self.vn_conv2 = RETILeakyReLU(64 // 3, 64 // 3)
        self.vn_conv3 = RETILeakyReLU(64 // 3 * 2, 64 // 3)
        self.vn_conv4 = RETILeakyReLU(64 // 3, 64 // 3)
        self.vn_conv5 = RETILeakyReLU(64 // 3 * 2, 64 // 3)
        self.vn_VnInv = VNStdFeature(2 * feat_dim, dim=3, normalize_frame=False)

        # VnInv를 대체하는 layer
        # self.se3_so3 = SE3ToSO3VNLinearLayer(2 * feat_dim, 2 * feat_dim) #

        if pooling == 'max':
            self.vnt_pool1 = VNTMaxPool(64 // 3)
            self.vnt_pool2 = VNTMaxPool(64 // 3)
            self.vnt_pool3 = VNTMaxPool(64 // 3)
            self.vnt_pool4 = VNTMaxPool(2 * feat_dim)

            self.vn_pool1 = VNMaxPool(64 // 3)
            self.vn_pool2 = VNMaxPool(64 // 3)
            self.vn_pool3 = VNMaxPool(64 // 3)
            self.vn_pool4 = VNMaxPool(2 * feat_dim)


        elif pooling == 'mean':
            self.pool1 = mean_pool
            self.pool2 = mean_pool
            self.pool3 = mean_pool
            self.pool4 = mean_pool

        self.vnt_conv6 = VNTLinearLeakyReLU(64 // 3 * 3, feat_dim, dim=4, share_nonlinearity=True)
        self.vn_conv6 = VNLinearLeakyReLU(64 // 3 * 3, feat_dim, dim=4, share_nonlinearity=True)
        # self.vn_conv7 = VNLinearLeakyReLU(feat_dim, feat_dim, dim=4, share_nonlinearity=True)

        self.vnt_linear0 = nn.Linear(3, 2 * feat_dim)
        self.vn_linear0 = nn.Linear(3, 2 * feat_dim)

        # self.global_inv = CrossMHA2D(d_model=1024, num_heads=8, dropout_p=0.2)

    def sum_row_vectors(self):
        w1 = self.vn_conv1.map_to_feat.weight().sum(dim=-1).abs().mean() # [m]
        w2 = self.vn_conv2.map_to_feat.weight().sum(dim=-1).abs().mean() # [m]
        w3 = self.vn_conv3.map_to_feat.weight().sum(dim=-1).abs().mean() # [m]
        w4 = self.vn_conv4.map_to_feat.weight().sum(dim=-1).abs().mean() # [m]
        w5 = self.vn_conv5.map_to_feat.weight().sum(dim=-1).abs().mean() # [m]
        w6 = self.vn_conv6.map_to_feat.weight().sum(dim=-1).abs().mean() # [m]
        weight_sum = (w1 + w2 + w3 + w4 + w5 + w6) / 6

        return weight_sum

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

        if merge:
            t_equiv = se3_equiv - so3_equiv
        else:
            t_equiv = se3_equiv - so3_equiv.detach()

        return t_equiv, r_equiv, inv

        # t, r, x = self.se3_so3(x)
        #
        # weight = self.se3_so3.map_to_feat1_raw
        # hatW = torch.softmax(weight, dim=-1) # 1024, 1024
        # gt = torch.matmul(torch.matmul(hatW, gt), hatW.transpose(-1, -2))
        # inv_loss = F.mse_loss(x, gt, reduction='mean')
        #
        # return -t, r, x, inv_loss # Trans.equiv, Rotation euiqv., invaraint: [batch, 1024, 3], [batch, 1024, 3], [batch, 1024, 1024]
        # # todo: output for last layer and hidden representation for equivariance
        # return x, x1, # -t_pred.view(batch_size//2, -1, 3)  # equiv. and inv. reps. : [batch, 1024, 3], [batch, 1024, 1024], [batch, 2, 3]


    def forward_se3(self, x):

        x = self.vnt_conv1(x) # (32, 21, 3, 1024, 20)
        x = self.vnt_conv2(x) # (32, 21, 3, 1024, 20)
        # x, t_pred = self.se3_so3(x) # (32, 21, 3, 1024, 20)
        x1 = self.pool1(x) # (32, 21, 3, 1024)

        x = get_graph_feature(x1, k=self.n_knn)
        x = self.vnt_conv3(x)
        x = self.vnt_conv4(x)
        x2 = self.pool2(x)

        x = get_graph_feature(x2, k=self.n_knn)
        x = self.vnt_conv5(x)
        x3 = self.pool3(x)

        x123 = torch.cat((x1, x2, x3), dim=1)

        x = self.vnt_conv6(x123)
        # pdb.set_trace()
        x_mean = x.mean(dim=-1, keepdim=True).expand(x.size())
        x = torch.cat((x, x_mean), 1)
        x = self.pool4(x)  # [batch, feature_dim, 3] = [batch, 1024, 3]
        x1, z0 = self.vnt_VnInv(x)
        x1 = self.vnt_linear0(x1)

        return x, x1 # x: r-t equiv. and r-t inv. [batch, 1024, 3], [batch, 1024, 1024]

    def forward_so3(self, x):

        # x_so = self.vn_conv1(x)
        # x_so = self.vn_conv2(x_so)

        x = self.vn_conv1(x) # (32, 21, 3, 1024, 20)
        x = self.vn_conv2(x) # (32, 21, 3, 1024, 20) # remove rotation

        x1 = self.pool1(x)  # (32, 21, 3, 1024)
        # x_so1 = self.pool1(x_so) # (32, 21, 3, 1024)

        x = get_graph_feature(x1, k=self.n_knn)
        # x_so = get_graph_feature(x_so1, k=self.n_knn)
        x = self.vn_conv3(x)
        # x_so = self.vn_conv3(x_so)
        x = self.vn_conv4(x)
        # x_so = self.vn_conv4(x_so)
        x2 = self.pool2(x)
        # x_so2 = self.pool2(x_so)

        x = get_graph_feature(x2, k=self.n_knn)
        # x_so = get_graph_feature(x_so2, k=self.n_knn)
        x = self.vn_conv5(x)
        # x_so = self.vn_conv5(x_so)
        x3 = self.pool3(x)
        # x_so3 = self.pool3(x_so)

        x123 = torch.cat((x1 , x2 , x3) , dim=1)
        # x_so123 = torch.cat((x_so1 , x_so2 , x_so3) , dim=1)

        x = self.vn_conv6(x123)
        # x_so = self.vn_conv6(x_so123)
        # pdb.set_trace()
        x_mean = x.mean(dim=-1, keepdim=True).expand(x.size())
        # x_somean = x_so.mean(dim=-1, keepdim=True).expand(x_so.size())
        x = torch.cat((x, x_mean), 1)
        # x_so = torch.cat((x_so, x_somean), 1)
        x = self.pool4(x)  # [batch, feature_dim, 3] = [batch, 1024, 3]
        # x_so = self.pool4(x_so)  # [batch, feature_dim, 3] = [batch, 1024, 3]
        x1, z0 = self.vn_VnInv(x)
        # x_so1, z_so0 = self.vn_VnInv(x_so)
        x1 = self.vn_linear0(x1)
        # x_so1 = self.vn_linear0(x_so1)

        return x, x1 # x: r equiv. and r inv. [batch, 1024, 3], [batch, 1024, 1024]

class SOT_Encoder(SOT_Encoder_v0):

    def __init__(self, feat_dim, null_dim):
        super(SOT_Encoder, self).__init__(feat_dim=feat_dim)
        self.n_knn = 20
        num_part = feat_dim
        self.null_dim = null_dim
        print("feat_dim is: ", feat_dim)

        pooling = 'mean'


        self.vnt_conv1 = VNTLinearLeakyReLU(2, 64 // 3)
        self.vnt_conv2 = VNTLinearLeakyReLU(64 // 3, 64 // 3)
        self.vnt_conv3 = VNTLinearLeakyReLU(64 // 3 * 2, 64 // 3)
        self.vnt_conv4 = VNTLinearLeakyReLU(64 // 3, 64 // 3)
        self.vnt_conv5 = VNTLinearLeakyReLU(64 // 3 * 2, 64 // 3)
        self.vnt_VnInv = VNTStdFeature(2 * feat_dim, dim=3, normalize_frame=False)


        self.vn_conv1 = RETILeakyReLU(2, 64 // 3, learn_null_dim=self.null_dim)
        self.vn_conv2 = RETILeakyReLU(64 // 3, 64 // 3, learn_null_dim=self.null_dim)
        self.vn_conv3 = RETILeakyReLU(64 // 3 * 2, 64 // 3, learn_null_dim=self.null_dim)
        self.vn_conv4 = RETILeakyReLU(64 // 3, 64 // 3, learn_null_dim=self.null_dim)
        self.vn_conv5 = RETILeakyReLU(64 // 3 * 2, 64 // 3, learn_null_dim=self.null_dim)
        self.vn_VnInv = VNStdFeature(2 * feat_dim, dim=3, normalize_frame=False)

        # VnInv를 대체하는 layer
        # self.se3_so3 = SE3ToSO3VNLinearLayer(2 * feat_dim, 2 * feat_dim) #

        if pooling == 'max':
            self.vnt_pool1 = VNTMaxPool(64 // 3)
            self.vnt_pool2 = VNTMaxPool(64 // 3)
            self.vnt_pool3 = VNTMaxPool(64 // 3)
            self.vnt_pool4 = VNTMaxPool(2 * feat_dim)

            self.vn_pool1 = VNMaxPool(64 // 3)
            self.vn_pool2 = VNMaxPool(64 // 3)
            self.vn_pool3 = VNMaxPool(64 // 3)
            self.vn_pool4 = VNMaxPool(2 * feat_dim)


        elif pooling == 'mean':
            self.pool1 = mean_pool
            self.pool2 = mean_pool
            self.pool3 = mean_pool
            self.pool4 = mean_pool

        self.vnt_conv6 = VNTLinearLeakyReLU(64 // 3 * 3, feat_dim, dim=4, share_nonlinearity=True)
        self.vn_conv6 = VNLinearLeakyReLU(64 // 3 * 3, feat_dim, dim=4, share_nonlinearity=True)
        # self.vn_conv7 = VNLinearLeakyReLU(feat_dim, feat_dim, dim=4, share_nonlinearity=True)

        self.vnt_linear0 = nn.Linear(3, 2 * feat_dim)
        self.vn_linear0 = nn.Linear(3, 2 * feat_dim)
