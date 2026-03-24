# -*- coding: utf-8 -*-
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
from typing import List, Tuple, Type
import torch
import torch.nn as nn
import torch.nn.functional as F
import warnings
import random
import os
import cv2
import numpy as np
warnings.filterwarnings('ignore')
def set_seed(seed=2026):
    """完全确定性的随机种子设置（支持单卡/多卡训练）"""
    # 基础随机性
    random.seed(seed)
    np.random.seed(seed)
    # PyTorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # 环境变量
    os.environ['PYTHONHASHSEED'] = str(seed)
    cv2.setRNGSeed(seed)  # OpenCV
    # 多进程数据加载的辅助函数
    def _init_worker(worker_id):
        worker_seed = seed + worker_id
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)
    return _init_worker  # 返回用于DataLoader的worker_init_fnprint
# 使用示例
seed = 2026
class MSRRevConv(nn.Module):
    def __init__(self, in_channels=256, out_channels=32, kernel_size=5, scale=4, padding=2, padding_mode='circular',
                 eps=1e-5):
        super(MSRRevConv, self).__init__()

        # 设置输出通道数，默认为与输入相同
        self.out_channels = out_channels if out_channels is not None else in_channels
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.scale = scale
        self.padding = padding
        self.padding_mode = padding_mode
        self.eps = eps

        self.channel_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),  # 归一化：稳定训练
            nn.GELU()  # 激活函数：增强非线性
        )
        # 原始卷积核 (kernel_size)
        self.weight_main = nn.Parameter(torch.randn(1, self.out_channels, kernel_size, kernel_size))
        # 新增大核 (7x7)
        self.weight_large = nn.Parameter(torch.randn(1, self.out_channels, 7, 7))
        # 新增小核 (3x3)
        self.weight_small = nn.Parameter(torch.randn(1, self.out_channels, 3, 3))

        # 三个核的融合权重
        self.kernel_alpha = nn.Parameter(torch.ones(3))

        # 通道自适应正则化 λ
        self.lam = nn.Parameter(torch.full((1, self.out_channels, 1, 1), 1e-3))

        # 初始化 softmax 权重
        with torch.no_grad():
            self.weight_main.copy_(self._softmax_kernel(self.weight_main))
            self.weight_large.copy_(self._softmax_kernel(self.weight_large))
            self.weight_small.copy_(self._softmax_kernel(self.weight_small))

    def forward(self, x):
        # 首先进行通道变换
        x_transformed = self.channel_conv(x)

        if self.padding > 0:
            x_padded = nn.functional.pad(x_transformed, pad=[self.padding, self.padding, self.padding, self.padding],
                                         mode=self.padding_mode, value=0)
        else:
            x_padded = x_transformed

        _, _, h, w = x_padded.shape

        # 上采样观测 Y_S
        STy = self.upsample(x_padded, scale=self.scale)
        if self.scale != 1:
            x_up = nn.functional.interpolate(x_padded, scale_factor=self.scale, mode='nearest')
        else:
            x_up = x_padded

        # 计算多尺度核 OTF
        FB_main = self.p2o(self.weight_main, (h * self.scale, w * self.scale))
        FB_large = self.p2o(self.weight_large, (h * self.scale, w * self.scale))
        FB_small = self.p2o(self.weight_small, (h * self.scale, w * self.scale))

        alphas = torch.softmax(self.kernel_alpha, dim=0)
        FB = alphas[0] * FB_main + alphas[1] * FB_large + alphas[2] * FB_small  # 融合核

        FBC = torch.conj(FB)
        F2B = torch.pow(torch.abs(FB), 2)
        FBFy = FBC * torch.fft.fftn(STy, dim=(-2, -1))#快速傅里叶变换

        # 使用通道自适应 λ
        FR = FBFy + torch.fft.fftn(self.lam * x_up, dim=(-2, -1))
        x1 = FB.mul(FR)#逐元素相乘

        FBR = torch.mean(self.splits(x1, self.scale), dim=-1, keepdim=False)
        invW = torch.mean(self.splits(F2B, self.scale), dim=-1, keepdim=False)
        invWBR = FBR.div(invW + self.lam)#逐元素相除

        FCBinvWBR = FBC * invWBR.repeat(1, 1, self.scale, self.scale)
        FX = (FR - FCBinvWBR) / self.lam

        out = torch.real(torch.fft.ifftn(FX, dim=(-2, -1)))

        if self.padding > 0:
            out = out[..., self.padding * self.scale:-self.padding * self.scale,
                  self.padding * self.scale:-self.padding * self.scale]

        return out

    def splits(self, a, scale):
        *leading_dims, W, H = a.size()
        W_s, H_s = W // scale, H // scale
        b = a.view(*leading_dims, scale, W_s, scale, H_s)
        permute_order = list(range(len(leading_dims))) + [len(leading_dims) + 1,
                                                          len(leading_dims) + 3,
                                                          len(leading_dims),
                                                          len(leading_dims) + 2]
        b = b.permute(*permute_order).contiguous()
        b = b.view(*leading_dims, W_s, H_s, scale * scale)
        return b

    def p2o(self, psf, shape):
        otf = torch.zeros(psf.shape[:-2] + shape).type_as(psf)
        otf[..., :psf.shape[-2], :psf.shape[-1]].copy_(psf)
        otf = torch.roll(otf, (-int(psf.shape[-2] / 2), -int(psf.shape[-1] / 2)), dims=(-2, -1))
        otf = torch.fft.fftn(otf, dim=(-2, -1))
        return otf

    def upsample(self, x, scale=3):
        z = torch.zeros((x.shape[0], x.shape[1], x.shape[2] * scale, x.shape[3] * scale)).type_as(x)
        z[..., ::scale, ::scale].copy_(x)
        return z

    @staticmethod
    def _softmax_kernel(k):
        B, C, H, W = k.shape
        k_ = k.view(B, C, -1)
        k_ = torch.softmax(k_, dim=-1)
        return k_.view(B, C, H, W)

class MaskDecoder_MS(nn.Module):
    def __init__(
        self,
        *,
        transformer_dim: int,
        transformer: nn.Module,
        num_multimask_outputs: int = 3,
        activation: Type[nn.Module] = nn.GELU,
        iou_head_depth: int = 3,
        iou_head_hidden_dim: int = 256,
    ) -> None:
        """
        Predicts masks given an image and prompt embeddings, using a
        transformer architecture.

        Arguments:
          transformer_dim (int): the channel dimension of the transformer
          transformer (nn.Module): the transformer used to predict masks
          num_multimask_outputs (int): the number of masks to predict
            when disambiguating masks
          activation (nn.Module): the type of activation to use when
            upscaling masks
          iou_head_depth (int): the depth of the MLP used to predict
            mask quality
          iou_head_hidden_dim (int): the hidden dimension of the MLP
            used to predict mask qualityBatchnormal
        """
        super().__init__()
        self.transformer_dim = transformer_dim
        self.transformer = transformer

        self.num_multimask_outputs = num_multimask_outputs
        self.iou_token = nn.Embedding(1, transformer_dim)
        self.num_mask_tokens = num_multimask_outputs + 1
        self.mask_tokens = nn.Embedding(self.num_mask_tokens, transformer_dim)#四个可学习令牌
        self.output_upscaling=MSRRevConv(in_channels=256, out_channels=32)#更好
        self.output_hypernetworks_mlps = nn.ModuleList(
            [
                MLP(transformer_dim, transformer_dim, transformer_dim // 8, 3)
                for i in range(self.num_mask_tokens)
            ]
        )
        self.iou_prediction_head = MLP(
            transformer_dim, iou_head_hidden_dim, self.num_mask_tokens, iou_head_depth
        )
    def forward(
        self,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        sparse_prompt_embeddings: torch.Tensor,
        dense_prompt_embeddings: torch.Tensor,
        multimask_output: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict masks given image and prompt embeddings.

        Arguments:
          image_embeddings (torch.Tensor): the embeddings from the image encoder
          image_pe (torch.Tensor): positional encoding with the shape of image_embeddings
          sparse_prompt_embeddings (torch.Tensor): the embeddings of the points and boxes
          dense_prompt_embeddings (torch.Tensor): the embeddings of the mask inputs
          multimask_output (bool): Whether to return multiple masks or a single
            mask.

        Returns:
          torch.Tensor: batched predicted masks
          torch.Tensor: batched predictions of mask quality
        """
        masks, iou_pred = self.predict_masks(
            image_embeddings=image_embeddings,
            image_pe=image_pe,
            sparse_prompt_embeddings=sparse_prompt_embeddings,
            dense_prompt_embeddings=dense_prompt_embeddings,
        )

        # Select the correct mask or masks for output
        if multimask_output:
            mask_slice = slice(1, None)
        else:
            mask_slice = slice(0, 1)

        masks = masks[:, mask_slice, :, :]
        iou_pred = iou_pred[:, mask_slice]
        # print('masks',masks.shape)#masks torch.Size([4, 1, 256, 256])
        return masks, iou_pred

    def predict_masks(
        self,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        sparse_prompt_embeddings: torch.Tensor,
        dense_prompt_embeddings: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predicts masks. See 'forward' for more details.LayerNorm"""
        # Concatenate output tokens  masktoken4个   iou 1个，所以就有5个
        output_tokens = torch.cat(
            [self.iou_token.weight, self.mask_tokens.weight], dim=0
        )
        output_tokens = output_tokens.unsqueeze(0).expand(
            sparse_prompt_embeddings.size(0), -1, -1
        )
        tokens = torch.cat((output_tokens, sparse_prompt_embeddings), dim=1)

        # Expand per-image data in batch direction to be per-print
        if image_embeddings.shape[0] != tokens.shape[0]:
            src = torch.repeat_interleave(image_embeddings, tokens.shape[0], dim=0)
        else:
            src = image_embeddings

        src = src + dense_prompt_embeddings
        pos_src = torch.repeat_interleave(image_pe, tokens.shape[0], dim=0)
        b, c, h, w = src.shape

        # Run the transformer
        # print(src.shape)
        # print(pos_src.shape)
        # print(tokens.shape)
        """
        torch.Size([12, 256, 64, 64])
        torch.Size([12, 256, 64, 64])
        token torch.Size([12, 7, 256])
        """
        hs, src = self.transformer(src, pos_src, tokens)
        # print(hs.shape)
        # print(src.shape)
        '''
        torch.Size([12, 7, 256])
        torch.Size([12, 4096, 256]
        '''
        iou_token_out = hs[:, 0, :]#第0个令牌 → IoU预测
        mask_tokens_out = hs[:, 1 : (1 + self.num_mask_tokens), :]#第1-4个令牌 → 掩码生成
        # Upscale mask embeddings and predict masks using the mask tokens
        src = src.transpose(1, 2).view(b, c, h, w)
        #print(src.shape)torch.Size([6, 256, 64, 64])
        upscaled_embedding = self.output_upscaling(src)
        #print(upscaled_embedding.shape)torch.Size([6, 32, 256, 256])
        hyper_in_list: List[torch.Tensor] = []
        for i in range(self.num_mask_tokens):
            hyper_in_list.append(
                self.output_hypernetworks_mlps[i](mask_tokens_out[:, i, :])
            )
        hyper_in = torch.stack(hyper_in_list, dim=1)
        b, c, h, w = upscaled_embedding.shape
        masks = (hyper_in @ upscaled_embedding.reshape(b, c, h * w)).reshape(b, -1, h, w)
        #%%
        iou_pred = self.iou_prediction_head(iou_token_out)
        return masks, iou_pred
class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int,
        sigmoid_output: bool = False,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim])
        )
        self.sigmoid_output = sigmoid_output

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        if self.sigmoid_output:
            x = F.sigmoid(x)
        return x
