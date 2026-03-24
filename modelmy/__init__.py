# -*- coding: utf-8 -*-
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
from .sam import Sam
from .image_encoder import ImageEncoderViT
from .mask_decoder import MaskDecoder
from .prompt_encoder import PromptEncoder
from .transformer import TwoWayTransformer
# 加载文件
# checkpoint = torch.load("sam_vit_b_01ec64.pth", map_location="cpu")
# # 查看文件内容
# print(type(checkpoint))  # 检查数据类型
# print(checkpoint.keys())  # 如果是字典，查看包含的键
checkpoint = None  # 跳过加载
