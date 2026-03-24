import glob
import torch
import torch.nn as nn
import torch.nn.functional as F
from modelmy.mask_decoder_upnoRes import MaskDecoder1
from modelmy.mask_decoder import MaskDecoder
from modelmy.prompt_encoder import PromptEncoder
from modelmy.transformer import TwoWayTransformer
from modelmy.tiny_vit_sam import TinyViT
from modelmy.repvit_cfgs import repvit_L_cfgs,repvit_m1_5_cfgs, repvit_m1_0_cfgs,repvit_m0_9_cfgs
from modelmy.repvit import RepViT
import os
import numpy as np
import onnxruntime as ort
import openvino as ov#pip install onnx onnxruntime

class MedSAM_Lite(nn.Module):
    def __init__(self,
                 image_encoder,
                 mask_decoder,
                 prompt_encoder
                 ):
        super().__init__()
        self.image_encoder = image_encoder
        self.mask_decoder = mask_decoder
        self.prompt_encoder = prompt_encoder
        #self.conv1_med = LowLevelFeatureExtractorMixed()  # b*64*1024*1024原始模型没有这个权重，所以会报错，也会增加参数量
        '''
        low_res_masks：低分辨率分割掩码，形状为 (B, 1, 256, 256)。
        iou_predictions：IoU 预测值，用于评估掩码的质量。
        '''
    def forward(self, image, boxes):
        image_embedding= self.image_encoder(image)  # (B, 256, 64, 64)#或者引入fs(Swin Lite)
        sparse_embeddings, dense_embeddings = self.prompt_encoder(
            points=None,
            boxes=boxes,
            masks=None,
        )
        #加低特征fast
        low_res_masks, iou_predictions = self.mask_decoder(
            #low_level_feature=None,
            image_embeddings=image_embedding,  # (B, 256, 64, 64)
            image_pe=self.prompt_encoder.get_dense_pe(),  # (1, 256, 64, 64)
            sparse_prompt_embeddings=sparse_embeddings,  # (B, 2, 256)
            dense_prompt_embeddings=dense_embeddings,  # (B, 256, 64, 64)
            multimask_output=False,
        )  # (B, 1, 256, 256)
        #加fs(多阶段）
        # low_res_masks, iou_predictions = self.mask_decoder(
        #     fs,
        #     image_embeddings=image_embedding,  # (B, 256, 64, 64)
        #     image_pe=self.prompt_encoder.get_dense_pe(),  # (1, 256, 64, 64)
        #     sparse_prompt_embeddings=sparse_embeddings,  # (B, 2, 256)
        #     dense_prompt_embeddings=dense_embeddings,  # (B, 256, 64, 64)
        #     multimask_output=False,
        # )  # (B, 1, 256, 256)
        return low_res_masks, iou_predictions  # 输出低分辨率掩码和IOU，medsam只有高分辨率
#处理后还原尺寸
    @torch.no_grad()
    def postprocess_masks(self, masks, new_size, original_size):
        """
        Do cropping and resizing
        """
        # Crop
        masks = masks[:, :, :new_size[0], :new_size[1]]
        # Resize
        masks = F.interpolate(
            masks,
            size=(original_size[0], original_size[1]),
            mode="bilinear",
            align_corners=False,
        )
        return masks
# 输入 1024 1024 掩码 256 256
# medsam_lite_image_encoder = TinyViT(
#     img_size=256,
#     in_chans=3,
#     embed_dims=[
#         64,  ## (64, 256, 256)
#         128,  ## (128, 128, 128)
#         160,  ## (160, 64, 64)
#         320  ## (320, 64, 64)
#     ],
#     depths=[2, 2, 6, 2],
#     num_heads=[2, 4, 5, 10],
#     window_sizes=[7, 7, 14, 7],
#     mlp_ratio=4.,
#     drop_rate=0.,
#     drop_path_rate=0.0,
#     use_checkpoint=False,
#     mbconv_expand_ratio=4.0,
#     local_conv_size=3,
#     layer_lr_decay=0.8,
# )
# medsam_lite_image_encoder= TinyViT(
#     img_size=256,
#     in_chans=3,
#     embed_dims=[
#         48,  ## (64, 256, 256)
#         96,  ## (128, 128, 128)
#         192,  ## (160, 64, 64)
#         384  ## (320, 64, 64)
#     ],
#     depths=[2, 2, 6, 2],
#     drop_rate=0.1,  # 定义mlp里面的神经元drop率
#     drop_path_rate=0.2,  # [2, 2, 6, 2]，一共2 2 2 6有12,所以每次都是线性递增 0 0.018 0.036这样，直到0.2
#     use_checkpoint=False,
#     mbconv_expand_ratio=4.0,
#     layer_lr_decay=0.8
# )
#repvit_L_cfgs,repvit_m1_5_cfgs(MedSAM Lite1 size: 17615408), repvit_m1_0_cfgs(10570092),repvit_m0_9_cfgs(9028368)
from modelmy.GSRepvit import LiteWaveRepViT
# from modelmy.repvit import RepViT
# from modelmy.repvit_cfgs import repvit_m0_9_cfgs
# medsam_lite_image_encoder =RepViT(
#         cfgs=repvit_m0_9_cfgs,
#         img_size=256
#         )
medsam_lite_image_encoder = LiteWaveRepViT()
medsam_lite_prompt_encoder = PromptEncoder(
    embed_dim=256,
    image_embedding_size=(64, 64),
    input_image_size=(256, 256),
    mask_in_chans=16
)
medsam_lite_mask_decoder = MaskDecoder1(
    num_multimask_outputs=3,
    transformer=TwoWayTransformer(
        depth=2,
        embedding_dim=256,
        mlp_dim=2048,
        num_heads=8,
    ),
    transformer_dim=256,
    iou_head_depth=3,
    iou_head_hidden_dim=256,
)
medsam_lite_model = MedSAM_Lite(
    image_encoder=medsam_lite_image_encoder,
    mask_decoder=medsam_lite_mask_decoder,
    prompt_encoder=medsam_lite_prompt_encoder
)

model_path = "/home/xyycyc/student/llqcuda0/segment_anymy/output/finetuneupnoResnoway/medsam_lite_best.pth"
model_name = "lite_medsam"  # 可以自定义输出文件名Rep


checkpoint = torch.load(model_path)  # 直接性
model_state_dict = checkpoint['modelmy']
new_state_dict = {k.replace('module.', ''): v for k, v in model_state_dict.items()}
medsam_lite_model.load_state_dict(new_state_dict, strict=True)  # 就改strict前面，选选哪一个


medsam_lite_model.prompt_encoder.input_image_size = (256, 256)
medsam_lite_model.to("cpu")
medsam_lite_model.eval()
os.makedirs("onnxmodels", exist_ok=True)
np.save("onnxmodels/positional_encoding.npy", medsam_lite_model.prompt_encoder.get_dense_pe().numpy())  #

image = torch.randn(1, 3, 256, 256)  # req grad?
prompt = {"points": None, "boxes": torch.tensor([[[[100.0, 200, 100, 200]]]]), "masks": None}


# 加载模型
#medsam_lite_model.load_state_dict(torch.load(model_path, map_location='cpu'))
checkpoint = torch.load(model_path)  # 直接性
model_state_dict = checkpoint['modelmy']#二选一
new_state_dict = {k.replace('module.', ''): v for k, v in model_state_dict.items()}
# 加载权重到模型
medsam_lite_model.load_state_dict(new_state_dict, strict=True)  # 就改strict前面，选选哪一个
medsam_lite_model.eval()

# 生成测试输出
image_embedding = medsam_lite_model.image_encoder(image)
sparse_embeddings, dense_embeddings = medsam_lite_model.prompt_encoder(**prompt)
mdin = {
    'image_embeddings': image_embedding,
    'image_pe': medsam_lite_model.prompt_encoder.get_dense_pe(),
    'sparse_prompt_embeddings': sparse_embeddings,
    'dense_prompt_embeddings': dense_embeddings,
    'multimask_output': False
}
low_res_masks, iou_predictions = medsam_lite_model.mask_decoder(**mdin)

# 定义动态轴
dynamic_axes_img = {'image': {0: 'batch_size'}, 'image_embedding': {0: 'batch_size'}}
dynamic_axes_prompt = {
    'points': {0: 'batch_size'},
    'boxes': {0: 'batch_size'},
    'masks': {0: 'batch_size'},
    'sparse_embeddings': {0: 'batch_size'},
    'dense_embeddings': {0: 'batch_size'}
}

# 导出ONNX模型
torch.onnx.export(
    medsam_lite_model.image_encoder,
    image,
    f"onnxmodels/{model_name}_image_encoder.onnx",
    input_names=['image'],
    output_names=['image_embedding'],
    dynamic_axes=dynamic_axes_img,

)

torch.onnx.export(
    medsam_lite_model.prompt_encoder,
    (None, torch.tensor([[[[100.0, 200, 100, 200]]]]), None),
    f"onnxmodels/{model_name}_prompt_encoder.onnx",
    input_names=['boxes', 'points', 'masks'],
    output_names=['sparse_embeddings', 'dense_embeddings'],
    dynamic_axes=dynamic_axes_prompt,

)

torch.onnx.export(
    medsam_lite_model.mask_decoder,
    mdin,
    f"onnxmodels/{model_name}_mask_decoder.onnx",
    input_names=list(mdin.keys()),
    output_names=['low_res_masks', 'iou_predictions'],

)

# 验证ONNX模型
ie = ort.InferenceSession(f"onnxmodels/{model_name}_image_encoder.onnx")
pe = ort.InferenceSession(f"onnxmodels/{model_name}_prompt_encoder.onnx")
md = ort.InferenceSession(f"onnxmodels/{model_name}_mask_decoder.onnx")
positional_encoding = np.load("onnxmodels/positional_encoding.npy")

o_image_embedding = ie.run(["image_embedding"], {"image": image.numpy()})[0]
o_sparse_embeddings, o_dense_embeddings = pe.run(
    ["sparse_embeddings", "dense_embeddings"],
    {"boxes": prompt["boxes"].numpy()}
)
o_low_res_masks, o_iou_predictions = md.run(
    ["low_res_masks", "iou_predictions"],
    {
        "image_embeddings": o_image_embedding,
        "image_pe": positional_encoding,
        "sparse_prompt_embeddings": o_sparse_embeddings,
        "dense_prompt_embeddings": o_dense_embeddings
    }
)

# 断言验证
assert np.allclose(o_image_embedding, image_embedding.detach().numpy(), atol=1e-03), "onnx and pytorch not close"
assert np.allclose(o_sparse_embeddings, sparse_embeddings.detach().numpy(), atol=1e-03), "onnx and pytorch not close"
assert np.allclose(o_dense_embeddings, dense_embeddings.detach().numpy(), atol=1e-03), "onnx and pytorch not close"
assert np.allclose(o_low_res_masks, low_res_masks.detach().numpy(), atol=1e-03), "onnx and pytorch not close"
assert np.allclose(o_iou_predictions, iou_predictions.detach().numpy(), atol=1e-03), "onnx and pytorch not close"
