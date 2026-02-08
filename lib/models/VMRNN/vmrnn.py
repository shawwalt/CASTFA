import math
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

import torch
import torch.nn as nn
from einops import rearrange
from timm.models.swin_transformer import PatchEmbed, PatchMerging
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from .vmamba import VSSBlock, SS2D  # 确保从正确的模块导入 VSSBlock 和 SS2
from typing import Optional, Callable
from functools import partial




class VSB(VSSBlock):
    def __init__(
        self,
        hidden_dim: int = 0,
        input_resolution: tuple = (224, 224), 
        drop_path: float = 0,
        norm_layer: Callable[..., nn.Module] = partial(nn.LayerNorm, eps=1e-6),
        attn_drop_rate: float = 0,
        d_state: int = 16,
        **kwargs
    ):
        super().__init__(
            hidden_dim=hidden_dim,
            input_resolution=input_resolution,
            drop_path=drop_path,
            norm_layer=norm_layer,
            attn_drop_rate=attn_drop_rate,
            d_state=d_state,
            **kwargs
        )
        self.linear = nn.Linear(hidden_dim * 2, hidden_dim)
        self.input_resolution = input_resolution

    def forward(self, x, hx=None):
        # H, W = self.input_resolution
        B, L, C = x.shape
        H, W = int(math.sqrt(L)), int(math.sqrt(L))
        # assert L == H * W, "input feature has wrong size"
        
        shortcut = x
        x = self.ln_1(x)

        if hx is not None:
            hx = self.ln_1(hx)
            x = torch.cat((x, hx), dim=-1)
            x = self.linear(x)
        x = x.view(B, H, W, C) 

        x = self.drop_path(self.self_attention(x))
 
        x = x.view(B, H * W, C)
        x = shortcut + x

        return x


class VMRNNCell(nn.Module):
    def __init__(self, hidden_dim, input_resolution,depth,
                 drop=0., attn_drop=0., drop_path=0., norm_layer=nn.LayerNorm, d_state=16, **kwargs):
        """
        Args:
        hidden_dim: Dimension of the hidden layer.
        input_resolution: Tuple of the input resolution.
        depth: Depth of the cell.
        drop, attn_drop, drop_path: Parameters for VSB.
        norm_layer: Normalization layer.
        d_state: State dimension for SS2D in VSB.
        """
        super(VMRNNCell, self).__init__()

        self.VSBs = nn.ModuleList(
            VSB(hidden_dim=hidden_dim, input_resolution=input_resolution,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path, norm_layer=norm_layer, attn_drop_rate=attn_drop,
                d_state=d_state, **kwargs)
            for i in range(depth))

    def forward(self, xt, hidden_states):
        if hidden_states is None:
            B, L, C = xt.shape
            hx = torch.zeros(B, L, C).to(xt.device)
            cx = torch.zeros(B, L, C).to(xt.device)
        else:
            hx, cx = hidden_states
        
        outputs = []
        for index, layer in enumerate(self.VSBs):
            if index == 0:
                x = layer(xt, hx)
                outputs.append(x)
            else:
                x = layer(outputs[-1], None)  # Assuming VSB does not use hx for layers after the first
                outputs.append(x)
                
        o_t = outputs[-1]
        Ft = torch.sigmoid(o_t)

        cell = torch.tanh(o_t)

        Ct = Ft * (cx + cell)
        Ht = Ft * torch.tanh(Ct)

        return Ht, (Ht, Ct)
    
class VMRNN(nn.Module):
    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, 
                 cell_depth=(2, 6, 2), drop_path=0.1, d_state=16):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        
        # 预计算三层分辨率 (正方形输入)
        self.resolutions = [
            (img_size // patch_size, img_size // patch_size),          # Layer 0: H/4
            (img_size // (patch_size * 2), img_size // (patch_size * 2)),  # Layer 1: H/8
            (img_size // (patch_size * 4), img_size // (patch_size * 4))   # Layer 2: H/16
        ]

        if isinstance(cell_depth, int):
            self.cell_depths = [cell_depth] * 3
        elif isinstance(cell_depth, (tuple, list)):
            assert len(cell_depth) == 3, f"cell_depth tuple length must be 3, got {len(cell_depth)}"
            self.cell_depths = list(cell_depth)
        else:
            raise ValueError(f"cell_depth must be int or tuple of length 3, got {type(cell_depth)}")
        
        if isinstance(drop_path, (tuple, list)):
            assert len(drop_path) == 3, f"drop_path tuple length must be 3, got {len(drop_path)}"
            self.drop_paths = list(drop_path)
        else:
            self.drop_paths = [drop_path] * 3
        
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim
        )
        
        self.cells = nn.ModuleList([
            VMRNNCell(
                hidden_dim=embed_dim * (2 ** i),
                input_resolution=self.resolutions[i],
                depth=self.cell_depths[i],
                drop_path=self.drop_paths[i],
                d_state=d_state
            ) for i in range(3)
        ])
        
        self.downsamples = nn.ModuleList([
            PatchMerging(
                input_resolution=self.resolutions[i],
                dim=embed_dim * (2 ** i)
            ) for i in range(3)
        ])

    def forward(self, x, hidden_states=None):
        """
        Args:
            x: (B, C, H, W) 正方形输入，H=W=img_size
            hidden_states: List[Optional[Tuple[Tensor, Tensor]]], length=3
        
        Returns:
            layer_outputs: List[Tensor] 3层输出特征
            new_hidden_states: List[Tuple[Tensor, Tensor]] 3层隐藏状态
            resolutions: List[Tuple[int, int]] 3层分辨率 [(H0,H0), (H1,H1), (H2,H2)]
        """
        B, C, H, W = x.shape
        # assert H == W == self.img_size, f"Input size {H}x{W} != expected {self.img_size}x{self.img_size}"
        
        x = self.patch_embed(x)
        if hidden_states is None:
            hidden_states = [None] * 3
        
        layer_outputs = []
        new_hidden_states = []
        
        for i in range(3):
            x, hx = self.cells[i](x, hidden_states[i])
            layer_outputs.append(x)
            new_hidden_states.append(hx)
            x = self.downsamples[i](x)
        
        return layer_outputs, new_hidden_states, self.resolutions


if __name__ == "__main__":
    # 设定参数
    # B, H, W, C = 2, 128, 128, 48  # batch, height, width, channels
    # L = H * W
    # depth = 2
    # input_resolution = (H, W)
    # input_r_infer = (2*H, 2*W)

    # # 创建输入
    # xt = torch.randn(B, 4*L, C).cuda()
    # hidden_states = None  # 初始状态为 None

    # # 实例化 cell
    # cell = VMRNNCell(
    #     hidden_dim=C,
    #     input_resolution=input_resolution,
    #     depth=depth,
    #     drop_path=[0.0, 0.1]  # 可传列表或标量
    # ).cuda()

    # # 前向传播
    # Ht, (new_hx, new_cx) = cell(xt, hidden_states)

    # # 打印结果
    # print("✅ VMRNNCell forward pass successful!")
    # print(f"Input shape: {xt.shape}")
    # print(f"Output Ht shape: {Ht.shape}")
    # print(f"New hidden state hx shape: {new_hx.shape}")
    # print(f"New cell state cx shape: {new_cx.shape}")

    # 方案1: 所有层使用相同深度 (depth=2)
    model1 = VMRNN(
        img_size=224,
        patch_size=4,
        cell_depth=2,  # 所有层深度=2
        embed_dim=48
    ).cuda()
    # 输出: Cell depths: [2, 2, 2]

    # 方案3: 深层更深 (捕获复杂时空依赖)
    model2 = VMRNN(
        img_size=224,
        patch_size=4,
        cell_depth=(2, 2, 2),  # 深度逐层增加
        embed_dim=16
    ).cuda()
    # 输出: Cell depths: [2, 3, 4]

    model3 = VMRNN(
        img_size=512,
        patch_size=4,
        cell_depth=(2, 2, 2),  # 深度逐层增加
        embed_dim=16
    ).cuda()
    model3.load_state_dict(model2.state_dict())

    # 时序推理测试
    B, T, C, H, W = 2, 5, 3, 512, 512
    video = torch.randn(B, T, C, H, W).cuda()

    hidden = None
    for t in range(T):
        outputs, hidden, res = model3(video[:, t], hidden)
        print(f"T={t} | L0: {res[0]} {outputs[0].shape} | L1: {res[1]} {outputs[1].shape} | L2: {res[2]} {outputs[2].shape}")