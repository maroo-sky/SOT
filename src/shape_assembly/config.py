from yacs.config import CfgNode as CN

# Miscellaneous configs
_C = CN()

# Experiment related
_C.exp = CN()
_C.exp.name           = ''
_C.exp.checkpoint_dir = ''
_C.exp.weight_file    = ''
_C.exp.gpus           = [0,1,2,3]
_C.exp.num_workers    = 8
_C.exp.batch_size     = 1
_C.exp.num_epochs     = 1000
_C.exp.log_dir        = ''
_C.exp.load_from      = ''
_C.exp.ckpt_name      = ''
_C.exp.vis_dir        = ''

# Model related
_C.model = CN()
_C.model.encoderA      = ''
_C.model.encoderB      = ''
_C.model.encoder      = ''
_C.model.encoder_geo  = ''
_C.model.pose_predictor_quat = ''
_C.model.pose_predictor_rot = ''
_C.model.pose_predictor_trans = ''
_C.model.corr_module  = ''
_C.model.sdf_predictor= ''
_C.model.aggregator   = ''
_C.model.pc_feat_dim = 512
_C.model.null_dim = 3
_C.model.transformer_feat_dim = 1024
_C.model.num_heads   = 4
_C.model.num_blocks  = 1
_C.model.recon_loss = False
_C.model.point_loss = False
_C.model.corr_feat = 'False'

# for SE(3)-VNN
_C.model.translation_embedding = False
_C.model.check_equiv = True
_C.model.with_corr = True
_C.model.with_adv = False
_C.model.rot_loss = 'geo'  #! 'geo' or 'L1'
_C.model.pointloss = 'L2' #! 'L2' or 'cham'
_C.model.close_eps = 0.1
_C.model.GoverD = 3

# for BiNet
_C.model.return_normals = False
_C.model.get_color = False
_C.model.k_neighbor = 24
_C.model.on_the_fly = False

_C.model.feature_max_deg = 2
_C.model.feature_num_channels = 4
_C.model.merge_type = '11'
_C.model.max_deg = 2
_C.model.num_channels = 4
_C.model.feature_num_layers = 2
_C.model.num_layers = 2
_C.model.div = 2
_C.model.head = 2
_C.model.predict_head = 2
_C.model.re_convert_k = 24
_C.model.num_key_points = 32
_C.model.key_mean_num = 24
_C.model.key_global_merge_coe = 4




# Classification Model related
_C.cls_model = CN()
_C.cls_model.encoder = ''
_C.cls_model.point_loss = False
_C.cls_model.recon_loss = False
_C.cls_model.corr_module = 'No'
_C.cls_model.pc_feat_dim = 512
_C.cls_model.null_dim = 3
_C.cls_model.num_heads = 4
_C.cls_model.num_blocks = 1
_C.cls_model.PCA_obb = False

# Data related
_C.data = CN()
_C.data.dataset = ''
_C.data.root_dir       = ''
_C.data.train_csv_file = ''
_C.data.val_csv_file  = ''
_C.data.num_pc_points  = 1024
_C.data.translation = ''

# Classification Task Data related
_C.cls_data = CN()
_C.cls_data.root_dir       = ''
_C.cls_data.train_csv_file = ''
_C.cls_data.val_csv_file  = ''
_C.cls_data.num_pc_points  = 1024
_C.cls_data.translation = ''

# Optimizer related
_C.optimizer = CN()
_C.optimizer.lr           = 1e-3
_C.optimizer.lr_decay     = 0.7
_C.optimizer.decay_step   = 2e4
_C.optimizer.weight_decay = 1e-6
_C.optimizer.lr_clip      = 1e-5

def get_cfg_defaults():
    return _C.clone()