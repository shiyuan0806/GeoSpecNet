"""
GeoSpecNet Light: Encoder-optimized variant for lower parameter count.
- MultiViewFusionEncoder: feat_size=8 (lighter ResNet), viewattn(64+256),
  ConvTranspose1d kernel 64 + interpolate to 128 (half ps params).
Same Geo-Spectral / DRSN / local encoder as GeoSpecPSCANet.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from pointnet2_ops.pointnet2_utils import gather_operation as gather_points, furthest_point_sample
from models.model_utils import *
from models.model_utils import *
from metrics.CD.chamfer3D.dist_chamfer_3D import chamfer_3DDist
from torchvision.models import resnet18, ResNet18_Weights
from einops import rearrange
from models.SVDFormer import SVFNet as SVFNet_Base
from timm.models.layers import DropPath, trunc_normal_
try:
    from knn_cuda import KNN
except ImportError:
    # Fallback if knn_cuda is not available
    KNN = None


class SpectralGraphConv(nn.Module):
    """Spectral Graph Convolution using Graph Fourier Transform"""
    def __init__(self, in_dim, out_dim, k=16):
        super(SpectralGraphConv, self).__init__()
        self.k = k
        self.in_dim = in_dim
        self.out_dim = out_dim
        
        # Learnable spectral filter
        self.spectral_filter = nn.Parameter(torch.randn(k, in_dim, out_dim))
        self.bn = nn.BatchNorm1d(out_dim)
        
    def forward(self, x, pos):
        """
        Args:
            x: (B, C, N) - point features
            pos: (B, 3, N) - point positions
        Returns:
            out: (B, out_dim, N) - transformed features
        """
        B, C, N = x.shape
        
        # Build graph adjacency using k-NN
        idx = knn(pos, self.k)  # (B, N, k)
        
        # Get neighbor features
        neighbor_features = indexing_neighbor(x, idx)  # (B, C, N, k)
        
        # Compute graph Laplacian approximation
        center_features = x.unsqueeze(-1).expand_as(neighbor_features)
        edge_features = neighbor_features - center_features
        
        # Apply spectral filtering
        # Approximate GFT using local neighborhood
        edge_features = edge_features.permute(0, 2, 3, 1)  # (B, N, k, C)
        
        # Apply learnable spectral filter
        out = torch.einsum('bnkc,kcd->bnd', edge_features, self.spectral_filter)
        out = out.permute(0, 2, 1)  # (B, out_dim, N)
        out = self.bn(out)
        
        return out


class spectral_domain_enhancement(nn.Module):
    """Point Cloud Spectral Adapter - adapts spatial features to spectral domain"""
    def __init__(self, dim, k=16, reduction=4):
        super(spectral_domain_enhancement, self).__init__()
        self.k = k
        self.dim = dim
        
        # Spectral transformation
        self.spectral_conv = SpectralGraphConv(dim, dim, k)
        
        # Channel attention for spectral-spatial fusion
        self.channel_attn = nn.Sequential(
            nn.Conv1d(dim, dim // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(dim // reduction, dim, 1),
            nn.Sigmoid()
        )
        
        # Spatial-spectral fusion
        self.fusion = nn.Conv1d(dim * 2, dim, 1)
        
    def forward(self, x, pos):
        """
        Args:
            x: (B, C, N) - spatial features
            pos: (B, 3, N) - point positions
        Returns:
            out: (B, C, N) - spectral-enhanced features
        """
        # Transform to spectral domain
        x_spectral = self.spectral_conv(x, pos)
        
        # Channel attention for adaptive fusion
        attn = self.channel_attn(x_spectral)
        x_spectral = x_spectral * attn
        
        # Fuse spatial and spectral features
        x_fused = torch.cat([x, x_spectral], dim=1)
        out = self.fusion(x_fused)
        
        return out


# ========== Multi-Scale Graph Convolution (MSGConv) ==========
class MSGConv(nn.Module):
    """Multi-Scale Graph Convolution for extracting multi-frequency geometric patterns"""
    def __init__(self, in_dim, out_dim, scales=[8, 16, 32]):
        super(MSGConv, self).__init__()
        self.scales = scales
        self.num_scales = len(scales)
        
        # Multi-scale spectral convolutions
        self.spectral_convs = nn.ModuleList([
            SpectralGraphConv(in_dim, out_dim // self.num_scales, k=k)
            for k in scales
        ])
        
        # Feature aggregation
        self.aggregation = nn.Sequential(
            nn.Conv1d(out_dim, out_dim, 1),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x, pos):
        """
        Args:
            x: (B, C, N) - input features
            pos: (B, 3, N) - point positions
        Returns:
            out: (B, out_dim, N) - multi-scale features
        """
        multi_scale_feats = []
        for conv in self.spectral_convs:
            feat = conv(x, pos)
            multi_scale_feats.append(feat)
        
        # Concatenate multi-scale features
        out = torch.cat(multi_scale_feats, dim=1)
        out = self.aggregation(out)
        
        return out


# ========== Geo-Spectral Collaborative Perception Module ==========
class GeoSpectralModule(nn.Module):
    """
    Combines Graph Fourier Transform with geometric attention
    for multi-scale feature extraction in both spectral and spatial domains
    """
    def __init__(self, in_dim, hidden_dim, out_dim):
        super(GeoSpectralModule, self).__init__()
        
        
        self.spectral_domain_enhancement = spectral_domain_enhancement(in_dim, k=16)
        self.msg_conv = MSGConv(in_dim, hidden_dim)
        
        # Geometric branch with local attention
        self.geo_conv1 = EdgeConv(in_dim, hidden_dim, k=16)
        self.geo_attn = self_attention(hidden_dim, hidden_dim, nhead=4)
        
        # Cross-modal fusion
        self.cross_attn = cross_attention(hidden_dim, hidden_dim, nhead=4)
        
        # Output projection
        self.out_proj = nn.Sequential(
            nn.Conv1d(hidden_dim * 2, out_dim, 1),
            nn.BatchNorm1d(out_dim),
            nn.GELU()
        )
        
    def forward(self, x, pos):
        """
        Args:
            x: (B, C, N) - input features
            pos: (B, 3, N) - point positions
        Returns:
            out: (B, out_dim, N) - geo-spectral features
        """
        # Spectral pathway
        x_spatial_enhanced = self.spectral_domain_enhancement(x, pos)
        x_spectral = self.msg_conv(x_spatial_enhanced, pos)
        
        # Geometric pathway
        x_geo = self.geo_conv1(x)
        x_geo = self.geo_attn(x_geo)
        
        # Cross-modal interaction
        x_spectral_enhanced = self.cross_attn(x_spectral, x_geo)
        
        # Fusion
        out = torch.cat([x_spectral_enhanced, x_geo], dim=1)
        out = self.out_proj(out)
        
        return out


# ========== Structure-Aware Gating Unit ==========
class StructureAwareGating(nn.Module):
    """Gate unit for dynamic region selection based on geometric complexity"""
    def __init__(self, dim):
        super(StructureAwareGating, self).__init__()
        
        self.complexity_estimator = nn.Sequential(
            nn.Conv1d(dim, dim // 2, 1),
            nn.BatchNorm1d(dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv1d(dim // 2, 1, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        """
        Args:
            x: (B, C, N) - input features
        Returns:
            gate: (B, 1, N) - gating scores
        """
        gate = self.complexity_estimator(x)
        return gate


# ========== Dynamic Region Selection Network (DRSN) ==========
class DRSN(nn.Module):
    """
    Dynamic Region Selection Network with dual-path refinement (light: hidden_dim=384, nhead=4).
    - Global semantic path for coarse geometry
    - Local detail path for fine structures
    """
    def __init__(self, channel=128, ratio=1, hidden_dim=384):
        super(DRSN, self).__init__()
        self.channel = channel
        self.hidden = hidden_dim
        self.ratio = ratio

        # Input projection
        self.conv_x = nn.Conv1d(3, 64, kernel_size=1)
        self.conv_x1 = nn.Conv1d(64, channel, kernel_size=1)
        self.conv_1 = nn.Conv1d(256, channel, kernel_size=1)
        self.conv_11 = nn.Conv1d(512, 256, kernel_size=1)

        # Structure-aware gating
        self.structure_gate = StructureAwareGating(channel * 2)

        # Global semantic path (nhead=4 for lighter params)
        self.global_attn = self_attention(channel * 2, hidden_dim, dropout=0.0, nhead=4)
        self.global_decoder = self_attention(hidden_dim, hidden_dim, dropout=0.0, nhead=4)

        # Local detail path with geo-spectral enhancement
        self.local_geo_spectral = GeoSpectralModule(256, hidden_dim, hidden_dim)
        self.local_attn = cross_attention(hidden_dim, hidden_dim, dropout=0.0, nhead=4)
        self.local_decoder = self_attention(hidden_dim, hidden_dim, dropout=0.0, nhead=4)

        # Path selection and fusion
        self.path_selector = nn.Sequential(
            nn.Conv1d(hidden_dim * 2 + channel, hidden_dim, 1),
            nn.GELU(),
            nn.Conv1d(hidden_dim, 1, 1),
            nn.Sigmoid()
        )
        size = int(hidden_dim / self.ratio)
        # Output layers
        self.relu = nn.GELU()
        self.conv_delta = nn.Conv1d(size, channel, kernel_size=1)
        self.conv_out1 = nn.Conv1d(channel, 64, kernel_size=1)
        self.conv_out = nn.Conv1d(64, 3, kernel_size=1)
        
        # Distance calculation
        self.cd_distance = chamfer_3DDist()
        self.sigma_d = 0.2
        self.embedding = SinusoidalPositionalEmbedding(hidden_dim)
        
    def forward(self, local_feat, coarse, f_g, partial):
        """
        Args:
            local_feat: (B, 256, N_local) - local geometric features
            coarse: (B, 3, N_coarse) - coarse point cloud
            f_g: (B, 512, 1) - global feature
            partial: (B, 3, N_partial) - partial input
        Returns:
            fine: (B, 3, N_fine) - refined point cloud
            F_L: (B, C, N_fine) - refined features
        """
        batch_size, _, N = coarse.size()
        
        # Feature preparation
        F = self.conv_x1(self.relu(self.conv_x(coarse)))
        f_g = self.conv_1(self.relu(self.conv_11(f_g)))
       
        F = torch.cat([F, f_g.repeat(1, 1, F.shape[-1])], dim=1)
        
        # Structure-aware gating for region identification
        structure_score = self.structure_gate(F)
        
        # Positional embedding based on chamfer distance
        half_cd = self.cd_distance(
            coarse.transpose(1, 2).contiguous(),
            partial.transpose(1, 2).contiguous()
        )[0] / self.sigma_d
        embd = self.embedding(half_cd).reshape(batch_size, self.hidden, -1).permute(2, 0, 1)
        
        # Global semantic path
        F_global = self.global_attn(F, embd)
        F_global_decoded = self.global_decoder(F_global)
        
        # Local detail path with geo-spectral processing
        # First extract geo-spectral features from local features
        local_feat_pos = coarse[:, :3, :local_feat.size(2)] if local_feat.size(2) < coarse.size(2) else coarse
        local_feat_enhanced = self.local_geo_spectral(local_feat, local_feat_pos)
        
        # Cross-attention between coarse features and enhanced local features
        F_local = self.local_attn(F_global, local_feat_enhanced)
        F_local_decoded = self.local_decoder(F_local)
        
        # Dynamic path selection based on structure complexity
        path_score = self.path_selector(
            torch.cat([F_global_decoded, F_local_decoded, f_g.repeat(1, 1, F_global_decoded.size(2))], 1)
        )
        
        # Adaptive fusion of two paths
        F_L = path_score * F_global_decoded + (1 - path_score) * F_local_decoded
        
        # Generate output
        F_L = self.conv_delta(F_L.reshape(batch_size, -1, N * self.ratio))
        
        O_L = self.conv_out(self.relu(self.conv_out1(F_L)))
        fine = coarse.repeat(1, 1, self.ratio) + O_L
        

        return fine, F_L


# ========== Multi-View Feature Extractor ==========
class ResEncoder(nn.Module):
    """ResNet-based encoder for multi-view depth images"""
    def __init__(self):
        super(ResEncoder, self).__init__()
        resnet = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        
    def forward(self, input_view):
        feat0 = self.relu(self.bn1(self.conv1(input_view)))
        x = self.maxpool(feat0)
        
        feat1 = self.layer1(x)
        feat2 = self.layer2(feat1)
        feat3 = self.layer3(feat2)
        feat4 = self.layer4(feat3)
        
        return feat4


# ========== Point Cloud Feature Extractor ==========
class PointCloudEncoder(nn.Module):
    """Encoder for extracting global features from partial point cloud"""
    def __init__(self, out_dim=256):
        super(PointCloudEncoder, self).__init__()
        self.sa_module_1 = PointNet_SA_Module_KNN(512, 16, 3, [64, 128], group_all=False, if_bn=False, if_idx=True)
        self.sa_module_2 = PointNet_SA_Module_KNN(128, 16, 128, [128, 256], group_all=False, if_bn=False, if_idx=True)
        self.sa_module_3 = PointNet_SA_Module_KNN(None, None, 256, [512, out_dim], group_all=True, if_bn=False)
        
    def forward(self, point_cloud):
        """
        Args:
            point_cloud: (B, 3, N)
        Returns:
            l3_points: (B, out_dim, 1)
        """
        l0_xyz = point_cloud
        l0_points = point_cloud
        
        l1_xyz, l1_points, idx1 = self.sa_module_1(l0_xyz, l0_points)
        l2_xyz, l2_points, idx2 = self.sa_module_2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.sa_module_3(l2_xyz, l2_points)
        
        return l3_points


# ========== Multi-View Fusion Encoder (Light) ==========
class MultiViewFusionEncoder(nn.Module):
    """Encoder combining point cloud and multi-view features (light: feat_size=8, ps kernel 64)."""
    def __init__(self, cfg):
        super(MultiViewFusionEncoder, self).__init__()
        self.channel = 64
        self.view_distance = cfg.NETWORK.view_distance
        self.ps_out_len = 128  # target length after ps + interpolate

        # Feature extractors (light: feat_size=8 -> backbone output 64)
        self.point_encoder = PointCloudEncoder(out_dim=256)
        img_layers, in_features = SVFNet_Base.get_img_layers('resnet18', feat_size=8)
        self.img_feature_extractor = nn.Sequential(*img_layers)

        # Multi-view attention (64 from image + 256 from point)
        self.viewattn = self_attention(64 + 256, 256, nhead=4)

        # Position encoding for views
        self.posmlp = MLP_CONV(3, [64, 256])

        # Coarse generation (ps: kernel 64 then interpolate to 128 to save params)
        self.relu = nn.GELU()
        self.sa = self_attention(self.channel * 8, self.channel * 8, dropout=0.0)
        self.ps = nn.ConvTranspose1d(512, self.channel, 64, bias=True)
        self.ps_refuse = nn.Conv1d(512 + self.channel, self.channel * 8, kernel_size=1)
        self.conv_out1 = nn.Conv1d(512 + self.channel * 4, 64, kernel_size=1)
        self.conv_out = nn.Conv1d(64, 3, kernel_size=1)

    def forward(self, points, depth):
        """
        Args:
            points: (B, 3, N) - partial point cloud
            depth: (BV, 3, H, W) - multi-view depth images
        Returns:
            f_g: (B, 512, 1) - global feature
            coarse: (B, 3, N_coarse) - coarse completion
        """
        batch_size, _, N = points.size()
        f_p = self.point_encoder(points)
        a = self.img_feature_extractor(depth)

        f_v = a.view(batch_size, 3, -1).transpose(1, 2).contiguous()
        view_point = torch.tensor(
            [0, 0, -self.view_distance, -self.view_distance, 0, 0, 0, self.view_distance, 0],
            dtype=torch.float32
        ).view(-1, 3, 3).permute(0, 2, 1).repeat(batch_size, 1, 1).to(depth.device)
        view_feature_1 = self.posmlp(view_point)
        f_v_ = self.viewattn(torch.cat([f_v, f_p.repeat(1, 1, f_v.size(2))], dim=1), view_feature_1.permute(2, 0, 1))
        f_v_ = F.adaptive_max_pool1d(f_v_, 1)
        f_g = torch.cat([f_p, f_v_], 1)

        # ps outputs (B, 64, 64); interpolate to (B, 64, 128) for rest of pipeline
        x = self.relu(self.ps(f_g))
        if x.size(2) != self.ps_out_len:
            x = F.interpolate(x, size=self.ps_out_len, mode='linear', align_corners=False)
        x = self.relu(self.ps_refuse(torch.cat([x, f_g.repeat(1, 1, x.size(2))], 1)))
        x2_d = self.sa(x).reshape(batch_size, self.channel * 4, N // 8)
        coarse = self.conv_out(self.relu(self.conv_out1(torch.cat([x2_d, f_g.repeat(1, 1, x2_d.size(2))], 1))))

        return f_g, coarse


# ========== Local Geometric Feature Extractor ==========

# ========== PointTransformer PGST Components ==========
def get_laplacian(adj_matrix, normalize=True):
    """Compute the graph Laplacian matrix."""
    if normalize:
        D = torch.sum(adj_matrix, dim=-1)
        D_inv_sqrt = torch.rsqrt(D + 1e-6)
        D_inv_sqrt = torch.diag_embed(D_inv_sqrt)
        L = torch.eye(adj_matrix.size(-1), device=adj_matrix.device) - \
            D_inv_sqrt @ adj_matrix @ D_inv_sqrt
    else:
        D = torch.sum(adj_matrix, dim=-1)
        D = torch.diag_embed(D)
        L = D - adj_matrix
    return L

def get_basis(center):
    """Compute basis from point centers."""
    B, G, _ = center.shape
    L = torch.cdist(center, center)  # (B, G, G)
    
    # Add small epsilon to avoid division by zero
    L = L + torch.eye(G, device=L.device).unsqueeze(0) * 1e-6
    
    # Convert distance to affinity matrix
    # Use exponential decay or inverse distance
    sigma = 0.1
    A = torch.exp(-L / sigma)  # (B, G, G)
    # Make symmetric
    A = (A + A.transpose(-2, -1)) / 2
    
    # Compute Laplacian
    L_mat = get_laplacian(A)
    
    # Compute eigenvectors - process batch by batch to avoid lazy wrapper issue
    Us = []
    for b in range(B):
        try:
            _, U_b = torch.linalg.eigh(L_mat[b])
            Us.append(U_b)
        except RuntimeError:
            # Fallback to identity matrix
            Us.append(torch.eye(G, device=L_mat.device))
    U = torch.stack(Us)
    
    return U

def sort(pts: torch.Tensor, idx: torch.Tensor):
    """Sort points by indices."""
    return torch.gather(pts, dim=1, index=idx.unsqueeze(-1).expand(-1, -1, pts.size(-1)))

def xyz2key(x, y, z, depth=8):
    """Convert xyz coordinates to Z-order keys."""
    # Convert to integers first
    x = x.long()
    y = y.long()
    z = z.long()
    
    key = torch.zeros_like(x)
    for i in range(depth):
        mask = 1 << i
        key = key | ((x & mask) << (2 * i + 2)) | ((y & mask) << (2 * i + 1)) | ((z & mask) << (2 * i + 0))
    return key

class PCSA(nn.Module):
    """Point Cloud Spectral Adapter from PointGST"""
    def __init__(self, dim, rank=32):
        super().__init__()
        self.rank = rank
        self.norm_ly1 = nn.LayerNorm(self.rank)
        self.norm_ly2 = nn.LayerNorm(self.rank)
        self.act = nn.SiLU()
        self.down = nn.Linear(dim, self.rank)
        self.up = nn.Linear(self.rank, dim)
        self.scale = 1.
        self.adapt1 = nn.Linear(self.rank, self.rank)
        nn.init.zeros_(self.adapt1.weight)
        nn.init.zeros_(self.adapt1.bias)
        self.drop_adapt1 = DropPath(0.)
        self.drop_adapt2 = DropPath(0.)
        self.drop_out = nn.Dropout(0.)
        nn.init.xavier_uniform_(self.down.weight)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, input, U, sub_U, idx):
        h = self.down(input)
        B0, group_num, group_size, _ = sub_U.shape
        G0 = group_num * group_size
        x = h[:, -G0:, :]
        h = self.act(h)
        sub_x0 = sort(x, idx[0])
        sub_x0 = sub_x0.reshape(B0, group_num, group_size, self.rank)
        x_f = U @ x
        h_f = x_f
        x_f = self.norm_ly1(x_f)
        x_f = h_f + self.drop_adapt1(self.act(self.drop_out(self.adapt1(x_f))))
        x = U.transpose(-2, -1) @ x_f
        sub_x_f0 = sub_U @ sub_x0
        sub_h_f0 = sub_x_f0
        sub_x_f0 = self.norm_ly2(sub_x_f0)
        sub_x_f0 = sub_h_f0 + self.drop_adapt2(self.act(self.drop_out(self.adapt1(sub_x_f0))))
        sub_x0 = sub_U.transpose(-2, -1) @ sub_x_f0
        sub_x0 = sub_x0.reshape(B0, G0, self.rank)
        sub_x0 = sort(sub_x0, idx[1])
        x = x + sub_x0
        h[:, -G0:, :] = x + h[:, -G0:, :]
        h = self.up(h)
        return h * self.scale

class Group(nn.Module):
    """FPS + KNN Grouping"""
    def __init__(self, num_group, group_size):
        super().__init__()
        self.num_group = num_group
        self.group_size = group_size
        if KNN is not None:
            self.knn = KNN(k=self.group_size, transpose_mode=True)
        else:
            self.knn = None

    def forward(self, xyz):
        """Input: B N 3, Output: B G M 3, center: B G 3"""
        batch_size, num_points, _ = xyz.shape
        # FPS sampling to get center indices
        fps_idx = furthest_point_sample(xyz, self.num_group)
        # Gather center points
        center = gather_points(xyz.transpose(1, 2).contiguous(), fps_idx).transpose(1, 2).contiguous()
        
        if self.knn is not None:
            _, idx = self.knn(xyz, center)
            assert idx.size(1) == self.num_group
            assert idx.size(2) == self.group_size
        else:
            raise NotImplementedError("KNN not available, need to implement fallback")
        idx_base = torch.arange(0, batch_size, device=xyz.device).view(-1, 1, 1) * num_points
        idx = idx + idx_base
        idx = idx.view(-1)
        neighborhood = xyz.view(batch_size * num_points, -1)[idx, :]
        neighborhood = neighborhood.view(batch_size, self.num_group, self.group_size, 3).contiguous()
        neighborhood = neighborhood - center.unsqueeze(2)
        return neighborhood, center

class Encoder(nn.Module):
    """Point Group Encoder"""
    def __init__(self, encoder_channel):
        super().__init__()
        self.encoder_channel = encoder_channel
        self.first_conv = nn.Sequential(
            nn.Conv1d(3, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 256, 1)
        )
        self.second_conv = nn.Sequential(
            nn.Conv1d(512, 512, 1),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, self.encoder_channel, 1)
        )

    def forward(self, point_groups):
        """point_groups: B G N 3 -> feature_global: B G C"""
        bs, g, n, _ = point_groups.shape
        point_groups = point_groups.reshape(bs * g, n, 3)
        feature = self.first_conv(point_groups.transpose(2, 1))
        feature_global = torch.max(feature, dim=2, keepdim=True)[0]
        feature = torch.cat([feature_global.expand(-1, -1, n), feature], dim=1)
        feature = self.second_conv(feature)
        feature_global = torch.max(feature, dim=2, keepdim=False)[0]
        return feature_global.reshape(bs, g, self.encoder_channel)

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., 
                 attn_drop=0., drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, adapt=True, rank=32):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, 
                              attn_drop=attn_drop, proj_drop=drop)
        self.adapt = adapt
        if adapt:
            self.gft_adapter = PCSA(dim, rank=rank)

    def forward(self, x, U, sub_U, idx):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        if self.adapt:
            t = self.gft_adapter(x, U, sub_U, idx)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        if self.adapt:
            x = x + t
        return x

class TransformerEncoder(nn.Module):
    def __init__(self, embed_dim=768, depth=4, num_heads=12, mlp_ratio=4., qkv_bias=False, 
                 qk_scale=None, drop_rate=0., attn_drop_rate=0., drop_path_rate=0., adapt=True, rank=32):
        super().__init__()
        self.blocks = nn.ModuleList([
            Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, 
                  qk_scale=qk_scale, drop=drop_rate, attn_drop=attn_drop_rate,
                  drop_path=drop_path_rate[i] if isinstance(drop_path_rate, list) else drop_path_rate,
                  adapt=adapt, rank=rank)
            for i in range(depth)])

    def forward(self, x, pos, U, sub_U, idx):
        for block in self.blocks:
            x = block(x + pos, U, sub_U, idx)
        return x

class PointTransformerPGST_LocalEncoder(nn.Module):
    """Local Geometric Encoder using PointTransformer with PGST"""
    def __init__(self, cfg):
        super().__init__()
        # Default PGST parameters
        self.trans_dim = 256  # Match encoder output dimension
        self.depth = 4
        self.drop_path_rate = 0.1
        self.num_heads = 8  # 256 / 8 = 32 heads_dim
        self.group_size = 32
        self.num_group = cfg.NETWORK.local_points // self.group_size  # Will reduce to local_number points
        self.encoder_dims = 256
        self.rank = 32
        #self.local = 32
        
        # Use FPS for grouping in local encoder context
        if KNN is not None:
            self.group_divider = Group(num_group=self.num_group, group_size=self.group_size)
        else:
            self.group_divider = None
            
        self.encoder = Encoder(encoder_channel=self.encoder_dims)
        
        # Positional embedding
        self.pos_embed = nn.Sequential(
            nn.Linear(3, 128),
            nn.GELU(),
            nn.Linear(128, self.trans_dim)
        )
        
        dpr = [x.item() for x in torch.linspace(0, self.drop_path_rate, self.depth)]
        self.blocks = TransformerEncoder(
            embed_dim=self.trans_dim,
            depth=self.depth,
            drop_path_rate=dpr,
            num_heads=self.num_heads,
            adapt=True,
            rank=self.rank,
        )
        
        self.norm = nn.LayerNorm(self.trans_dim)
        self.local_number = cfg.NETWORK.local_points
        self.output_proj = nn.Conv1d(self.trans_dim, 256, 1)
        self.pos_embedding_head = nn.Sequential(
            nn.Linear(self.num_group, self.trans_dim),
            nn.BatchNorm1d(self.trans_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(self.trans_dim, self.trans_dim),
            nn.BatchNorm1d(self.trans_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(self.trans_dim, self.local_number)
        )

    def forward(self, input):
        """input: (B, 3, N) -> output: (B, 256, local_number)"""
        # Transpose to (B, N, 3)
        pts = input.transpose(1, 2).contiguous()
        
        # Sample to local_number points
        idx = furthest_point_sample(pts, self.local_number)
        pts_sampled = gather_points(input, idx).transpose(1, 2).contiguous()  # (B, local_number, 3)
        
        #print("==============", self.group_divider, self.local_number, self.num_group, self.group_size)
        if self.group_divider is not None and self.local_number == self.num_group * self.group_size:
            # Use PGST grouping if possible
            
            neighborhood, center = self.group_divider(pts_sampled)
            U = get_basis(center)
            B, G, _ = center.shape

            c = center * 100
            key = xyz2key(c[:, :, 1], c[:, :, 0], c[:, :, 2])
            _, idx0 = torch.sort(key)
            _, idx1 = torch.sort(idx0)
            sub_center = sort(center, idx0)
            #group_size = self.local
            group_size = self.num_group
            group_num = G // group_size
            sub_U = get_basis(sub_center.reshape(B * group_num, group_size, 3)).reshape(B, group_num, group_size, group_size)
            
            group_input_tokens = self.encoder(neighborhood)  # (B, G, 256)
            pos = self.pos_embed(center)  # (B, G, 256)
            x = self.blocks(group_input_tokens, pos, U, sub_U, [idx0, idx1])  # (B, G, 256)
            x = self.norm(x)  # (B, G, 256)
            
            # Convert to (B, C, G) for upsampling
            x = x.transpose(1, 2)  # (B, 256, G)


            
            
            # Upsample from G groups back to local_number points using interpolation
            # We need to expand from (B, 256, 32) to (B, 256, 1024)
            x = self.pos_embedding_head(x)
            #x = F.interpolate(x, size=self.local_number, mode='linear', align_corners=False)
            
            out = self.output_proj(x)  # (B, 256, local_number)
        
        
        return out


class LocalGeometricEncoder(nn.Module):
    def __init__(self, cfg):
        super(LocalGeometricEncoder, self).__init__()
        # Use PointTransformer PGST instead of EdgeConv
        self.encoder = PointTransformerPGST_LocalEncoder(cfg)

    def forward(self, input):
        """input: (B, 3, N) -> output: (B, 256, local_number)"""
        return self.encoder(input)

# ========== GeoSpecNet Main Model ==========
class GeoSpecNet(nn.Module):
    """
    GeoSpecNet: Point Cloud Completion with Spectral Domain Enhancement
    
    Architecture:
    1. Multi-view fusion encoder (from PointSea)
    2. Local geometric encoder
    3. Geo-spectral collaborative perception
    4. Dynamic region selection network for iterative refinement
    """
    def __init__(self, cfg):
        super(GeoSpecNet, self).__init__()
        
        # Encoders
        self.encoder = MultiViewFusionEncoder(cfg)
        self.local_encoder = LocalGeometricEncoder(cfg)
        
        # Refinement parameters
        self.merge_points = cfg.NETWORK.merge_points
        
        # Two-stage DRSN refinement
        self.refine1 = DRSN(channel=128, ratio=cfg.NETWORK.step1, hidden_dim=384)
        self.refine2 = DRSN(channel=128, ratio=cfg.NETWORK.step2, hidden_dim=384)

        
        
    def forward(self, partial, depth):
        """
        Args:
            partial: (B, N, 3) - partial input point cloud
            depth: (BV, 3, H, W) - multi-view depth images
        Returns:
            coarse: (B, N_coarse, 3) - coarse completion
            fine1: (B, N_fine1, 3) - first refinement
            fine2: (B, N_fine2, 3) - second refinement (final output)
        """
        # Transpose to (B, 3, N)
        partial = partial.transpose(1, 2).contiguous()
        
        # Multi-view fusion encoding
        feat_g, coarse = self.encoder(partial, depth)
       
        # Local geometric feature extraction
        local_feat = self.local_encoder(partial)
       
        # Merge partial and coarse for refinement input
        coarse_merge = torch.cat([partial, coarse], dim=2)
        coarse_merge = gather_points(
            coarse_merge,
            furthest_point_sample(coarse_merge.transpose(1, 2).contiguous(), self.merge_points)
        )
        
        
        # Two-stage refinement with DRSN

        fine1, F_L_1 = self.refine1(local_feat, coarse_merge, feat_g, partial)
        
        fine2, F_L_2 = self.refine2(local_feat, fine1, feat_g, partial)


        
        
        # Transpose back to (B, N, 3)
        return (
            coarse.transpose(1, 2).contiguous(),
            fine1.transpose(1, 2).contiguous(),
            fine2.transpose(1, 2).contiguous()
        )


class Discriminator(nn.Module):
    """Point-cloud discriminator using PointNet global features."""

    def __init__(self, feat_size: int = 256):
        super().__init__()
        # A minimal PointNet-like stem
        self.stem = nn.Sequential(
            nn.Conv1d(3, 64, 1), nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU(inplace=True),
            nn.Conv1d(128, feat_size, 1), nn.BatchNorm1d(feat_size), nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(feat_size, feat_size // 2), nn.ReLU(inplace=True),
            nn.Linear(feat_size // 2, 1)
        )

    def forward(self, pcd: torch.Tensor):
        # pcd: (B, N, 3)
        x = pcd.transpose(1, 2).contiguous()
        x = self.stem(x)
        x = torch.max(x, dim=2, keepdim=False)[0]
        logit = self.head(x)
        return logit.squeeze(-1)
        
# Model alias for compatibility (encoder-light variant)
Model = GeoSpecNet


if __name__ == '__main__':
    # Test / param count for GeoSpecPSCANet_light
    import os
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    
    # Mock config
    class Config:
        class NETWORK:
            view_distance = 1.5
            local_points = 512
            merge_points = 1024
            step1 = 4
            step2 = 2
    
    cfg = Config()
    
    model = GeoSpecNet(cfg).cuda()
    model.eval()
    
    # Create dummy inputs
    from models_PointSea.mv_utils_zs import PCViews_Real
    render = PCViews_Real(TRANS=-cfg.NETWORK.view_distance)
    
    input_pc = torch.rand(2, 2048, 3).cuda()
    depth = render.get_img(input_pc)
    
    with torch.no_grad():
        outputs = model(input_pc, depth)
    
    print("GeoSpecPSCANet_light output shapes:")
    for i, output in enumerate(outputs):
        print(f"  Stage {i}: {output.shape}")
