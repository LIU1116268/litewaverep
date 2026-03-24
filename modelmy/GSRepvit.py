import torch.nn as nn
from pytorch_wavelets import DWTForward
import torch.nn.functional as F
from timm.layers import SqueezeExcite
import torch
from torch import Tensor

def _make_divisible(v, divisor, min_value=None):
    """
    This function is taken from the original tf repo.
    It ensures that all layers have a channel number that is divisible by 8
    It can be seen here:
    https://github.com/tensorflow/models/blob/master/research/slim/nets/mobilenet/mobilenet.py
    :param v:
    :param divisor:
    :param min_value:
    :return:
    """
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    # Make sure that round down does not go down by more than 10%.
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v
#WaveletGateDownsample (WGD) 小波变换的频域分解
class WGD(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(WGD, self).__init__()
        self.wt = DWTForward(J=1, mode='zero', wave='haar')#输出包括低频分量（LL）和高频分量（HL、LH、HH）
        self.conv_bn_relu = nn.Sequential(
                                    nn.Conv2d(in_ch*3, in_ch, kernel_size=1, stride=1),
                                    #nn.BatchNorm2d(in_ch),
                                    RepBN2d(in_ch),
                                    nn.ReLU(inplace=True),
                                    )
        #将高频的三个子带（HL、LH、HH）拼接后（通道数为 in_ch*3）通过 1x1 卷积压缩回 in_ch 通道，接 BatchNorm 和 ReLU 激活。
        self.outconv_bn_relu_L = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1),
            #nn.BatchNorm2d(out_ch),
            RepBN2d(out_ch),
            nn.ReLU(inplace=True),
        )
        #对低频分量（LL）进行 1x1 卷积调整通道数至 out_ch，接 BatchNorm 和 ReLU
        self.outconv_bn_relu_H = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1),
            #nn.BatchNorm2d(out_ch),
            RepBN2d(out_ch),
            nn.ReLU(inplace=True),
        )
        #对处理后的高频特征进行 1x1 卷积调整通道数至 out_ch，接 BatchNorm 和 ReLU
        self.sigmod = nn.Sigmoid()

    def forward(self, x):
        """
        浅层网络通常捕获的是低级特征（如边缘、纹理等），高频信息（yH）包含更多细节和噪声，而低频信息（yL）承载了更稳定的结构信息。
        低频分量经过小波变换后保留了图像的主体能量分布，其幅度变化更平缓，适合通过sigmoid生成0-1之间的平滑权重，避免高频噪声对门控的干扰。
        """
        yL, yH = self.wt(x)
        y_HL = yH[0][:,:,0,::]
        y_LH = yH[0][:,:,1,::]
        y_HH = yH[0][:,:,2,::]
        yH = torch.cat([y_HL, y_LH, y_HH], dim=1)
        yH = self.conv_bn_relu(yH)
        yL = self.outconv_bn_relu_L(yL)
        yH = self.outconv_bn_relu_H(yH)
        yL_gate = self.sigmod(yL)
        return  yH * yL_gate
class RepBN2d(nn.Module):
    def __init__(self, channels):
        super(RepBN2d, self).__init__()
        self.alpha = nn.Parameter(torch.ones(1))
        self.bn = nn.BatchNorm2d(channels)  # 使用BatchNorm2d
    def forward(self, x):
        # BatchNorm2d处理四维输入数据
        x = self.bn(x) + self.alpha * x  # BatchNorm + alpha * input
        return x
class Residual(torch.nn.Module):
    def __init__(self, m, drop=0.):
        super().__init__()
        self.m = m
        self.drop = drop
    def forward(self, x):
        if self.training and self.drop > 0:
            return x + self.m(x) * torch.rand(x.size(0), 1, 1, 1,
                                              device=x.device).ge_(self.drop).div(1 - self.drop).detach()
        else:
            return x + self.m(x)

    @torch.no_grad()
    def fuse(self):
        if isinstance(self.m, Conv2d_BN):
            m = self.m.fuse()
            assert(m.groups == m.in_channels)
            identity = torch.ones(m.weight.shape[0], m.weight.shape[1], 1, 1)
            identity = torch.nn.functional.pad(identity, [1 ,1 ,1 ,1])
            m.weight += identity.to(m.weight.device)
            return m
        elif isinstance(self.m, torch.nn.Conv2d):
            m = self.m
            assert(m.groups != m.in_channels)
            identity = torch.ones(m.weight.shape[0], m.weight.shape[1], 1, 1)
            identity = torch.nn.functional.pad(identity, [1 ,1 ,1 ,1])
            m.weight += identity.to(m.weight.device)
            return m
        else:
            return self
class Conv2d_BN(torch.nn.Sequential):
    def __init__(self, a, b, ks=1, stride=1, pad=0, dilation=1, groups=1, bn_weight_init=1, resolution=-10000):
        super().__init__()
        # 1. 保持原卷积层不变
        self.add_module('c', torch.nn.Conv2d(
            a, b, ks, stride, pad, dilation, groups, bias=False))
        # 2. 替换BN为RepBN2d
        self.add_module('bn', RepBN2d(b))  # 核心修改点
        # 3. 初始化RepBN2d中的BN部分参数（与原逻辑一致）
        torch.nn.init.constant_(self.bn.bn.weight, bn_weight_init)
        torch.nn.init.constant_(self.bn.bn.bias, 0)

    @torch.no_grad()
    def fuse(self):
        """融合卷积与RepBN2d为单层卷积（需适配重参数化设计）"""
        c, bn = self._modules.values()
        w = bn.bn.weight / (bn.bn.running_var + bn.bn.eps) ** 0.5
        w = c.weight * w[:, None, None, None]
        b = bn.bn.bias - bn.bn.running_mean * bn.bn.weight / (bn.bn.running_var + bn.bn.eps) ** 0.5
        # 额外处理alpha项（将alpha*x合并到卷积偏置）
        b += bn.alpha * torch.ones_like(b)  # 近似等效

        fused_conv = torch.nn.Conv2d(
            w.size(1) * self.c.groups, w.size(0), w.shape[2:],
            stride=self.c.stride, padding=self.c.padding,
            dilation=self.c.dilation, groups=self.c.groups
        )
        fused_conv.weight.data.copy_(w)
        fused_conv.bias.data.copy_(b)
        return fused_conv

#%%
class HalfConv(nn.Module):
    def __init__(self, dim: int, n_div: int = 2, kernel_size: int = 3, stride: int = 1):
        """
        dim: 输入通道数
        n_div: 将通道切为 n_div 份，这里用 2 表示一半做卷积、一半不动
        kernel_size: 半卷积使用的卷积核尺寸（默认3）
        stride: 步长（默认1）
        """
        super().__init__()
        assert n_div >= 2, "n_div 至少为 2 才有“半卷积”之意"
        self.dim_conv = dim // n_div  # 需要卷积的通道数
        self.dim_skip = dim - self.dim_conv  # 保留不变的通道数
        padding = kernel_size // 2  # 保持特征图尺寸不变
        self.stride = stride

        # 仅对前半部分做标准卷积（这里不使用BN，保持轻量与通用）
        self.partial_conv = nn.Conv2d(self.dim_conv, self.dim_conv,
                                      kernel_size=kernel_size, stride=stride,
                                      padding=padding, bias=False)

        # 当 stride>1 时，需要下采样跳过部分
        if stride > 1:
            self.skip_pool = nn.AvgPool2d(kernel_size=stride, stride=stride)
        else:
            self.skip_pool = nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        # 按通道拆分为 [卷积部分, 跳过部分]
        x_conv, x_skip = torch.split(x, [self.dim_conv, self.dim_skip], dim=1)

        # 只对"卷积部分"做3x3卷积
        x_conv = self.partial_conv(x_conv)

        # 对跳过部分做下采样（如果需要）
        x_skip = self.skip_pool(x_skip)

        # 拼接回去，形成"半卷积"的输出
        out = torch.cat((x_conv, x_skip), dim=1)
        return out
def channel_shuffle(x: Tensor, groups: int) -> Tensor:
    b, c, h, w = x.shape
    if groups <= 1 or c % groups != 0:
        return x
    channels_per_group = c // groups
    # 形状变换：B, (g * cpg), H, W -> B, g, cpg, H, W
    x = x.view(b, groups, channels_per_group, h, w)
    # 交换组维与通道内维：B, cpg, g, H, W
    x = x.transpose(1, 2).contiguous()
    # 展平回原通道维度：B, C, H, W
    x = x.view(b, c, h, w)
    return x

class SEGate(nn.Module):
    def __init__(self, dim: int, reduction: int = 4):
        """
        dim: 通道数
        reduction: 降维比（越大代表越轻量）
        """
        super().__init__()
        hidden = max(dim // reduction, 4)  # 保底不小于4，避免极小通道数时退化
        self.pool = nn.AdaptiveAvgPool2d(1)  # 全局平均池化，得到通道级描述
        self.fc1 = nn.Conv2d(dim, hidden, kernel_size=1, bias=True)
        self.act = nn.SiLU(inplace=True)  # 较平滑的激活，训练更稳定
        self.fc2 = nn.Conv2d(hidden, dim, kernel_size=1, bias=True)
        self.gate = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        w = self.pool(x)
        w = self.fc1(w)
        w = self.act(w)
        w = self.fc2(w)
        w = self.gate(w)
        return x * w  # 通道重标定

class DWConvPW(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 3, stride: int = 1):
        """
        dim: 通道数（深度卷积和逐点卷积的输入/输出通道）
        kernel_size: 深度卷积核大小
        stride: 步长（默认1）
        """
        super().__init__()
        padding = kernel_size // 2
        self.dw = nn.Conv2d(dim, dim, kernel_size=kernel_size,
                            stride=stride, padding=padding, groups=dim, bias=False)
        self.pw = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.act = nn.GELU()  # 轻量非线性提升表达

        # 当 stride>1 时，需要处理跳跃连接
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        x = self.dw(x)
        x = self.pw(x)
        x = self.act(x)
        return x

class GSRPHC(nn.Module):
    def __init__(self, dim: int, groups: int = 3,
                 n_div: int = 2, se_reduction: int = 4,
                 shuffle_groups: int = 3, dw_kernel: int = 3,
                 stride: int = 1):
        """
        dim: 输入/输出通道数
        groups: 通道分组数量（论文默认3组）
        n_div: HalfConv中"卷积份数"划分（默认2 -> 一半卷积）
        se_reduction: SE门控的降维比
        shuffle_groups: channel shuffle 的分组数（通常与 groups 相同）
        dw_kernel: 深度卷积核大小（3/5均可）
        stride: 步长（默认1）
        """
        super().__init__()
        assert groups >= 1, "groups 至少为 1"
        self.stride = stride

        # 计算每组通道数，余数并入最后一组，保证总通道数不变
        base = dim // groups
        remainder = dim - base * (groups - 1)
        group_dims = [base] * (groups - 1) + [remainder]

        # 为每一组构建 HalfConv
        self.group_blocks = nn.ModuleList([
            HalfConv(d, n_div=n_div, kernel_size=3, stride=stride) for d in group_dims
        ])

        # 记录一些元信息
        self.groups = groups
        self.shuffle_groups = shuffle_groups if (dim % shuffle_groups == 0) else 1
        self.mix = DWConvPW(dim, kernel_size=dw_kernel, stride=1)

        # 全局门控：SE
        self.se = SEGate(dim, reduction=se_reduction)
        self.res_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        # 简单的归一化层（可选）：在轻量模型中常用 LayerNorm2d/BN
        self.norm = nn.BatchNorm2d(dim)

        # 当 stride>1 时，需要处理跳跃连接的下采样
        if stride > 1:
            self.downsample = nn.Sequential(
                nn.AvgPool2d(kernel_size=stride, stride=stride),
                nn.Conv2d(dim, dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(dim)
            )
        else:
            self.downsample = nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        identity = x

        # 处理跳跃连接（如果需要下采样）
        if self.stride > 1:
            identity = self.downsample(identity)

        base = x.shape[1] // self.groups
        remainder = x.shape[1] - base * (self.groups - 1)
        group_dims = [base] * (self.groups - 1) + [remainder]

        xs = torch.split(x, group_dims, dim=1)

        # 2) 每组做 HalfConv（仅一半通道卷积）
        outs = []
        for t, blk in zip(xs, self.group_blocks):
            outs.append(blk(t))

        # 3) 组级拼接
        out = torch.cat(outs, dim=1)

        # 4) Channel Shuffle：跨组打散通道（若通道数不可整除则自动跳过）
        out = channel_shuffle(out, self.shuffle_groups)

        # 5) 轻量空间/通道混合（深度可分离卷积）
        out = self.mix(out)

        # 6) 全局通道门控（SE）
        out = self.se(out)
        out = self.norm(out)
        out = identity + self.res_scale * out
        return out

class GRSHC_GS(nn.Module):
    """
    用 GS-HalfConv 替换原 CGHalfConv 内部的三组 HalfConv，并额外引入
    shuffle + 深度可分离卷积 + SE 门控 + 残差缩放。
    """
    def __init__(self, dim: int, stride: int = 1):
        super().__init__()
        self.block = GSRPHC(dim=dim, groups=3, n_div=2,
                                se_reduction=4, shuffle_groups=3,
                                dw_kernel=3, stride=stride)
    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)
#%%
class RepVGGDW(torch.nn.Module):
    def __init__(self, ed) -> None:
        super().__init__()
        #self.conv = Conv2d_BN(ed, ed, 3, 1, 1, groups=ed)
        self.conv = GRSHC_GS(ed)  # 多尺度空洞深度卷积
        self.conv1 = torch.nn.Conv2d(ed, ed, 1, 1, 0, groups=ed)
        self.dim = ed
        self.bn = torch.nn.BatchNorm2d(ed)
    def forward(self, x):
        return self.bn((self.conv(x) + self.conv1(x)) + x)
    @torch.no_grad()
    def fuse(self):
        conv = self.conv.fuse()
        conv1 = self.conv1

        conv_w = conv.weight
        conv_b = conv.bias
        conv1_w = conv1.weight
        conv1_b = conv1.bias

        conv1_w = torch.nn.functional.pad(conv1_w, [1 ,1 ,1 ,1])

        identity = torch.nn.functional.pad(torch.ones(conv1_w.shape[0], conv1_w.shape[1], 1, 1, device=conv1_w.device), [1 ,1 ,1 ,1])

        final_conv_w = conv_w + conv1_w + identity
        final_conv_b = conv_b + conv1_b

        conv.weight.data.copy_(final_conv_w)
        conv.bias.data.copy_(final_conv_b)

        bn = self.bn
        w = bn.weight / (bn.running_var + bn.eps )**0.5
        w = conv.weight * w[:, None, None, None]
        b = bn.bias + (conv.bias - bn.running_mean) * bn.weight / \
            (bn.running_var + bn.eps )**0.5
        conv.weight.data.copy_(w)
        conv.bias.data.copy_(b)
        return conv
#%%
class RepViTBlock(nn.Module):
    def __init__(self, inp, hidden_dim, oup, kernel_size, stride, attn_type, use_hs):
        super(RepViTBlock, self).__init__()
        assert stride in [1, 2]
        self.identity = stride == 1 and inp == oup
        assert(hidden_dim == 2 * inp)
        # 动态选择注意力模块
        if attn_type == "eca":
            self.attn = SqueezeExcite(inp, 0.25)
        elif attn_type == "se":
            self.attn = SqueezeExcite(inp, 0.25)
        else:
            self.attn = nn.Identity()
        if stride == 2:
            self.token_mixer = nn.Sequential(#kernel_size3×3卷积核      令牌混合器
                #Conv2d_BN(inp, inp, kernel_size, stride if inp != 320 else 1, (kernel_size - 1) // 2, groups=inp),
                #RMSDC1(inp, inp, stride=stride if inp != 320 else 1),
                GRSHC_GS(inp, stride=stride if inp != 320 else 1),
                self.attn,  # 直接嵌入注意力
                Conv2d_BN(inp, oup, ks=1, stride=1, pad=0)#有1  1 后面点积才是可分离卷积
            )
            self.channel_mixer = Residual(nn.Sequential(
                Conv2d_BN(oup, 2 * oup, 1, 1, 0),
                nn.GELU() if use_hs else nn.GELU(),
                #nn.Hardswish(inplace=True) if use_hs else nn.GELU(),
                Conv2d_BN(2 * oup, oup, 1, 1, 0, bn_weight_init=0),
            ))
        else:
            self.token_mixer = nn.Sequential(
                RepVGGDW(inp),
                self.attn,  # 直接嵌入注意力
            )
            if self.identity:
                self.channel_mixer = Residual(nn.Sequential(
                    Conv2d_BN(inp, hidden_dim, 1, 1, 0),
                    nn.GELU() if use_hs else nn.GELU(),
                    #nn.Hardswish(inplace=True) if use_hs else nn.GELU(),
                    Conv2d_BN(hidden_dim, oup, 1, 1, 0, bn_weight_init=0),
                ))
            else:
                self.channel_mixer = nn.Sequential(
                    Conv2d_BN(inp, hidden_dim, 1, 1, 0),
                    nn.GELU() if use_hs else nn.GELU(),
                    #nn.Hardswish(inplace=True) if use_hs else nn.GELU(),
                    Conv2d_BN(hidden_dim, oup, 1, 1, 0, bn_weight_init=0),
                )
    def forward(self, x):
        return self.channel_mixer(self.token_mixer(x))
def get_repvit_tiny_config():
    return [
        [3, 2, 128, "se", 0, 1],
        [3, 2, 128, None, 0, 1],

        # Stage 3 (160通道)
        [3, 2, 160, None, 1, 2],
        [3, 2, 160, "se", 1, 1],
        [3, 2, 160, None, 1, 1],
        [3, 2, 160, "se", 1, 1],
        [3, 2, 160, None, 1, 1],
        [3, 2, 160, "se", 1, 1],

        # Stage 4 (320通道)
        [3, 2, 320, None, 1, 1],
        [3, 2, 320, "se", 1, 1]
    ]
#%%
class  LiteWaveRepViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.cfgs = get_repvit_tiny_config()
        # Initial patch embedding (H/2 -> H/4)
        self.patch_embed = nn.Sequential(
            Conv2d_BN(3, 32, 3, 1, 1),  # H/2
            nn.GELU(),
            Conv2d_BN(32, 64, 3, 1, 1)  # H/4
        )
        # Build stages
        layers = []
        input_channel = 64
        for k, t, c, attn_type, use_hs, s in self.cfgs:
            output_channel = _make_divisible(c,8)
            exp_size = _make_divisible(input_channel * t,8)
            layers.append(RepViTBlock(input_channel, exp_size, output_channel, k, s,attn_type, use_hs))
            input_channel = output_channel#收入channel总是上一个输出channel
        self.blocks = nn.ModuleList(layers)
        self.neck = nn.Sequential(
            nn.Conv2d(320, 256, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256)
        )
        self.WGD = WGD(64,64)

    def forward(self, x):
        x = self.patch_embed(x)
        x=self.WGD(x)
        for i, block in enumerate(self.blocks):
            x = block(x)
        return self.neck(x)
