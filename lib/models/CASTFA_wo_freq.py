from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import math
import logging
import numpy as np
from os.path import join

import torch
from torch import nn
import torch.nn.functional as F
import torch.utils.model_zoo as model_zoo

# from lib.models.DCNv2_latest.dcn_v2 import DCN
from lib.models.DCNv2_latest.dcn_v2 import DCN


import matplotlib.pyplot as plt

from lib.models.WaveletNet import WaveletNet
from lib.models.VMRNN.vmrnn import VMRNN
from lib.models.SENet.se_net import SELayer, SEBottleneck
from lib.models.SENet.attn_block import CrossTransformerBlock
os.environ['CUDA_VISIBLE_DEVICES'] = "1"

BN_MOMENTUM = 0.1
logger = logging.getLogger(__name__)

def get_model_url(data='imagenet', name='dla34', hash='ba72cf86'):
    return join('http://dl.yf.io/dla/models', data, '{}-{}.pth'.format(name, hash))


def conv3x3(in_planes, out_planes, stride=1):
    "3x3 convolution with padding"
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)


class BasicBlock(nn.Module):
    def __init__(self, inplanes, planes, stride=1, dilation=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3,
                               stride=stride, padding=dilation,
                               bias=False, dilation=dilation)
        self.bn1 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=1, padding=dilation,
                               bias=False, dilation=dilation)
        self.bn2 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.stride = stride

    def forward(self, x, residual=None):
        if residual is None:
            residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        # out = out[:,:,0:residual.shape[2],0:residual.shape[3]]

        out += residual

        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    expansion = 2

    def __init__(self, inplanes, planes, stride=1, dilation=1):
        super(Bottleneck, self).__init__()
        expansion = Bottleneck.expansion
        bottle_planes = planes // expansion
        self.conv1 = nn.Conv2d(inplanes, bottle_planes,
                               kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(bottle_planes, momentum=BN_MOMENTUM)
        self.conv2 = nn.Conv2d(bottle_planes, bottle_planes, kernel_size=3,
                               stride=stride, padding=dilation,
                               bias=False, dilation=dilation)
        self.bn2 = nn.BatchNorm2d(bottle_planes, momentum=BN_MOMENTUM)
        self.conv3 = nn.Conv2d(bottle_planes, planes,
                               kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.stride = stride

    def forward(self, x, residual=None):
        if residual is None:
            residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out += residual
        out = self.relu(out)

        return out


class BottleneckX(nn.Module):
    expansion = 2
    cardinality = 32

    def __init__(self, inplanes, planes, stride=1, dilation=1):
        super(BottleneckX, self).__init__()
        cardinality = BottleneckX.cardinality
        # dim = int(math.floor(planes * (BottleneckV5.expansion / 64.0)))
        # bottle_planes = dim * cardinality
        bottle_planes = planes * cardinality // 32
        self.conv1 = nn.Conv2d(inplanes, bottle_planes,
                               kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(bottle_planes, momentum=BN_MOMENTUM)
        self.conv2 = nn.Conv2d(bottle_planes, bottle_planes, kernel_size=3,
                               stride=stride, padding=dilation, bias=False,
                               dilation=dilation, groups=cardinality)
        self.bn2 = nn.BatchNorm2d(bottle_planes, momentum=BN_MOMENTUM)
        self.conv3 = nn.Conv2d(bottle_planes, planes,
                               kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.stride = stride

    def forward(self, x, residual=None):
        if residual is None:
            residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out += residual
        out = self.relu(out)

        return out


class Root(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, residual):
        super(Root, self).__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, 1,
            stride=1, bias=False, padding=(kernel_size - 1) // 2)
        self.bn = nn.BatchNorm2d(out_channels, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.residual = residual

    def forward(self, *x):
        children = x
        x = self.conv(torch.cat(x, 1))
        x = self.bn(x)
        if self.residual:
            x += children[0]
        x = self.relu(x)

        return x


class Tree(nn.Module):
    def __init__(self, levels, block, in_channels, out_channels, stride=1,
                 level_root=False, root_dim=0, root_kernel_size=1,
                 dilation=1, root_residual=False):
        super(Tree, self).__init__()
        if root_dim == 0:
            root_dim = 2 * out_channels
        if level_root:
            root_dim += in_channels
        if levels == 1:# 递归模块创建过程
            self.tree1 = block(in_channels, out_channels, stride,
                               dilation=dilation)
            self.tree2 = block(out_channels, out_channels, 1,
                               dilation=dilation)
        else:
            self.tree1 = Tree(levels - 1, block, in_channels, out_channels,
                              stride, root_dim=0,
                              root_kernel_size=root_kernel_size,
                              dilation=dilation, root_residual=root_residual)
            self.tree2 = Tree(levels - 1, block, out_channels, out_channels,
                              root_dim=root_dim + out_channels,
                              root_kernel_size=root_kernel_size,
                              dilation=dilation, root_residual=root_residual)
        if levels == 1:
            self.root = Root(root_dim, out_channels, root_kernel_size,
                             root_residual)
        self.level_root = level_root
        self.root_dim = root_dim
        self.downsample = None
        self.project = None
        self.levels = levels
        if stride > 1:
            self.downsample = nn.MaxPool2d(stride, stride=stride)
        if in_channels != out_channels:
            self.project = nn.Sequential(
                nn.Conv2d(in_channels, out_channels,
                          kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(out_channels, momentum=BN_MOMENTUM)
            )

    def forward(self, x, residual=None, children=None):
        children = [] if children is None else children
        bottom = self.downsample(x) if self.downsample else x
        residual = self.project(bottom) if self.project else bottom
        if self.level_root:
            children.append(bottom)
        x1 = self.tree1(x, residual)
        if self.levels == 1:
            x2 = self.tree2(x1)
            x = self.root(x2, x1, *children)
        else:
            children.append(x1)
            x = self.tree2(x1, children=children)
        return x


class DLA(nn.Module): # Deep Layer Aggragation
    def __init__(self, levels, channels, num_classes=1000,
                 block=BasicBlock, residual_root=False, linear_root=False):
        super(DLA, self).__init__()
        self.channels = channels
        self.num_classes = num_classes
        self.base_layer = nn.Sequential(
            nn.Conv2d(3, channels[0], kernel_size=7, stride=1,
                      padding=3, bias=False),
            nn.BatchNorm2d(channels[0], momentum=BN_MOMENTUM),
            nn.ReLU(inplace=True))  # 初步特征提取，不改变图像尺度
        self.level0 = self._make_conv_level(
            channels[0], channels[0], levels[0]) # 第一层尺度不变
        self.level1 = self._make_conv_level(
            channels[0], channels[1], levels[1], stride=2) # 下采样一次
        self.level2 = Tree(levels[2], block, channels[1], channels[2], 2,
                           level_root=False,
                           root_residual=residual_root)
        self.level3 = Tree(levels[3], block, channels[2], channels[3], 2,
                           level_root=True, root_residual=residual_root) # level_root=True表示指代当前输出可以作为最终输出
        self.level4 = Tree(levels[4], block, channels[3], channels[4], 2,
                           level_root=True, root_residual=residual_root)
        self.level5 = Tree(levels[5], block, channels[4], channels[5], 2,
                           level_root=True, root_residual=residual_root)

    def _make_level(self, block, inplanes, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or inplanes != planes:
            downsample = nn.Sequential(
                nn.MaxPool2d(stride, stride=stride),
                nn.Conv2d(inplanes, planes,
                          kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(planes, momentum=BN_MOMENTUM),
            )

        layers = []
        layers.append(block(inplanes, planes, stride, downsample=downsample))
        for i in range(1, blocks):
            layers.append(block(inplanes, planes))

        return nn.Sequential(*layers)

    def _make_conv_level(self, inplanes, planes, convs, stride=1, dilation=1):
        modules = []
        for i in range(convs): # level代表BLK堆叠数CBR
            modules.extend([
                nn.Conv2d(inplanes, planes, kernel_size=3,
                          stride=stride if i == 0 else 1,
                          padding=dilation, bias=False, dilation=dilation),
                nn.BatchNorm2d(planes, momentum=BN_MOMENTUM),
                nn.ReLU(inplace=True)])
            inplanes = planes
        return nn.Sequential(*modules)

    def forward(self, x):
        y = []
        x = self.base_layer(x)
        for i in range(6): # shawalt 少了一层
            # print(i)
            x = getattr(self, 'level{}'.format(i))(x)
            y.append(x)
            
        return y

    def load_pretrained_model(self, data='imagenet', name='dla34', hash='ba72cf86'):
        # fc = self.fc
        if name.endswith('.pth'):
            model_weights = torch.load(data + name)
        else:
            model_url = get_model_url(data, name, hash)
            model_weights = model_zoo.load_url(model_url)
        num_classes = len(model_weights[list(model_weights.keys())[-1]])
        self.fc = nn.Conv2d(
            self.channels[-1], num_classes,
            kernel_size=1, stride=1, padding=0, bias=True)
        self.load_state_dict(model_weights)
        # self.fc = fc


def dla34(pretrained=True, **kwargs):  # DLA-34
    model = DLA([1, 1, 1, 2, 2, 1],
                [16, 32, 64, 128, 256, 512],
                block=BasicBlock, **kwargs)
    if pretrained:
        model.load_pretrained_model(data='imagenet', name='dla34', hash='ba72cf86')
    return model

class Identity(nn.Module):

    def __init__(self):
        super(Identity, self).__init__()

    def forward(self, x):
        return x


def fill_fc_weights(layers):
    for m in layers.modules():
        if isinstance(m, nn.Conv2d):
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)


def fill_up_weights(up):
    w = up.weight.data
    f = math.ceil(w.size(2) / 2)
    c = (2 * f - 1 - f % 2) / (2. * f)
    for i in range(w.size(2)):
        for j in range(w.size(3)):
            w[0, 0, i, j] = \
                (1 - math.fabs(i / f - c)) * (1 - math.fabs(j / f - c))
    for c in range(1, w.size(0)):
        w[c, 0, :, :] = w[0, 0, :, :]


class DeformConv(nn.Module):
    def __init__(self, chi, cho):
        super(DeformConv, self).__init__()
        self.actf = nn.Sequential(
            nn.BatchNorm2d(cho, momentum=BN_MOMENTUM),
            nn.ReLU(inplace=True)
        )
        self.conv = DCN(chi, cho, kernel_size=(3,3), stride=1, padding=1, dilation=1, deformable_groups=1)
        # self.conv = nn.Conv2d(chi, cho, kernel_size=(3, 3), stride=1, padding=1, dilation=1)


    def forward(self, x):
        x = self.conv(x)
        x = self.actf(x)
        return x

class IDAUp(nn.Module): # 基本特征聚合单元DLA Unit
    def __init__(self, o, channels, up_f):
        super(IDAUp, self).__init__()
        for i in range(1, len(channels)):
            # print(len(channels))
            c = channels[i]
            f = int(up_f[i])  
            proj = DeformConv(c, o)
            node = DeformConv(o, o)
     
            up = nn.ConvTranspose2d(o, o, f * 2, stride=f, 
                                    padding=f // 2, output_padding=0,
                                    groups=o, bias=False) # 使用转置卷积上采样
            fill_up_weights(up)

            setattr(self, 'proj_' + str(i), proj)
            setattr(self, 'up_' + str(i), up)
            setattr(self, 'node_' + str(i), node)
                 
        
    def forward(self, layers, startp, endp):
        for i in range(startp + 1, endp):
            upsample = getattr(self, 'up_' + str(i - startp))
            project = getattr(self, 'proj_' + str(i - startp))
            layers[i] = upsample(project(layers[i]))
            #layers[i] = project(layers[i])
            node = getattr(self, 'node_' + str(i - startp))
            layers[i] = node(layers[i] + layers[i - 1])

class DLAUp(nn.Module):
    def __init__(self, startp, channels, scales, in_channels=None):
        super(DLAUp, self).__init__()
        self.startp = startp
        if in_channels is None:
            in_channels = channels
        self.channels = channels
        channels = list(channels)
        scales = np.array(scales, dtype=int)
        for i in range(len(channels) - 1): # 为每层创建IDA聚合块
            j = -i - 2  # j的计算依据
            setattr(self, 'ida_{}'.format(i),
                    IDAUp(channels[j], in_channels[j:],
                          scales[j:] // scales[j])) # 递归创建
            scales[j + 1:] = scales[j]
            in_channels[j + 1:] = [channels[j] for _ in channels[j + 1:]]

    def forward(self, layers):
        out = [layers[-1]] # start with 32
        for i in range(len(layers) - self.startp - 1): # 
            ida = getattr(self, 'ida_{}'.format(i))
            ida(layers, len(layers) -i - 2, len(layers))
            out.insert(0, layers[-1])
        return out


class CASTFA(nn.Module):
    def __init__(self, heads, final_kernel,
                  head_conv, out_channel=0):
        super(CASTFA, self).__init__()
        self.first_level = 0  # int(np.log2(down_ratio))
        self.last_level = 3  # last_level
        self.base = dla34(pretrained=True)
        channels = [16, 32, 64, 128, 256, 512]  # self.base.channels
        scales = [2 ** i for i in range(len(channels[self.first_level:]))]  
        self.dla_up = DLAUp(self.first_level, channels[self.first_level:], scales) # 只选择最浅的3层做空间信息聚合

        channelsFuse = [16, 16, 32, 64]

        self.first_level = 1  # int(np.log2(down_ratio))
        self.last_level = 4  # last_level

        if out_channel == 0:
            out_channel = channelsFuse[self.first_level]
        
        # frequency fusion
        channel_freq = [32, 64, 128, 256]
        self.haar = WaveletNet(channel_list=channel_freq, reduction=16)
        self.freq_proj = nn.ModuleList(nn.Conv2d(in_channels=12, out_channels=channel_freq[i], kernel_size=1) for i in range(len(channel_freq)))
        self.fusion_se = nn.ModuleList([
            SELayer(channel=channel_freq[i]) for i in range(len(channel_freq))
        ])

        # time domain branch
        embedding_t = 96 # 这里增大了维度
        channel_t_in = [embedding_t, 2*embedding_t, 4*embedding_t]
        channel_t = [64, 128, 256]
        self.rnn = VMRNN(
            img_size=512,
            patch_size=4,
            cell_depth=(2, 2, 2),
            embed_dim=embedding_t
        )
        self.fusion_se_t = nn.ModuleList([
            SEBottleneck(in_channels=channel_t_in[i], mid_channels=channel_t[i], out_channels=channel_t[i]) for i in range(len(channel_t))
        ])

        # used for inference
        self.rnn_clone = VMRNN(
            img_size=1024,
            patch_size=4,
            cell_depth=(2, 2, 2),
            embed_dim=embedding_t
        )

        # spatial and time cross interaction
        dim_scaling = 4
        self.cross_attn =nn.ModuleList([
            CrossTransformerBlock(
                dim_q=c, 
                dim_kv=c, 
                dim_inner=dim_scaling * c,
                num_heads=8, 
                ffn_expansion_factor=2.66,
                bias=False,
                LayerNorm_type='WithBias'
            )  for c in channel_t
        ]) 

        # layer fusion
        channelsFuse = [16, 32, 64, 128, 256]
        if out_channel == 0:
            out_channel = channelsFuse[self.first_level]
        self.first_level = 0  # int(np.log2(down_ratio))
        self.last_level = 5  # last_level
        self.ida_up = IDAUp(out_channel, channelsFuse[self.first_level:self.last_level],
                            [2 ** i for i in range(self.last_level - self.first_level)])

        self.heads = heads
        for head in self.heads:
            classes = self.heads[head]
            if head_conv > 0:
                fc = nn.Sequential(
                    nn.Conv2d(channelsFuse[self.first_level], head_conv,
                              kernel_size=3, padding=1, bias=True),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(head_conv, classes,
                              kernel_size=final_kernel, stride=1,
                              padding=final_kernel // 2, bias=True))
                if 'hm' in head:
                    fc[-1].bias.data.fill_(-2.19)
                else:
                    fill_fc_weights(fc)
            else:
                fc = nn.Conv2d(channelsFuse[self.first_level], classes,
                               kernel_size=final_kernel, stride=1,
                               padding=final_kernel // 2, bias=True)
                if 'hm' in head:
                    fc.bias.data.fill_(-2.19)
                else:
                    fill_fc_weights(fc)
            self.__setattr__(head, fc)

    def forward(self, x):

        xx = x[:, :, 0, :, :] # b c t h w 取当前帧
        layersspatial = self.base(xx) # 提取当前帧特征, 还没有做IDA，只有HDA

        _, coeff = self.haar(xx)
        layersfreq = []
        for i in range(len(coeff)):
            layersfreq.append(self.freq_proj[i](coeff[i]))

        layersspatial = self.dla_up(layersspatial)
        for i in range(1, 5):
            layersspatial[i] = self.fusion_se[i-1](layersfreq[i-1] + layersspatial[i])
            layersspatial[i].contiguous()

        layerstemporal = None
        hidden = None
        hiddens = []
        if self.training:
            for t in range(x.shape[2]):
                layerstemporal, hidden, res = self.rnn(x[:, :, t, :, :], hidden)
                hiddens.append(hidden)
        else:
            for t in range(x.shape[2]):
                layerstemporal, hidden, res = self.rnn_clone(x[:, :, t, :, :], hidden)
                hiddens.append(hidden)
        for i in range(2, 5):
            B, L, C = layerstemporal[i-2].shape
            H, W = int(math.sqrt(L)), int(math.sqrt(L))
            layerstemporal[i-2] = self.fusion_se_t[i-2](layerstemporal[i-2].view(B, H, W, C).permute(0, 3, 1, 2)) + layersfreq[i-1]
            layersspatial[i] = self.cross_attn[i-2](layerstemporal[i-2], layersspatial[i])
        
        y = []
        for i in range(self.last_level - self.first_level):
            y.append(layersspatial[i].clone().contiguous())
        self.ida_up(y, 0, len(y))

        z = {}
        for head in self.heads:
            z[head] = self.__getattr__(head)(y[-1])
        return [z]

    def train(self, mode = True):
        if not mode:
            self.rnn_clone.load_state_dict(self.rnn.state_dict())
        return super().train(mode)

def CASTFADet_wo_freq(heads, head_conv=128):
    model = CASTFA(heads,final_kernel=1,
                 head_conv=head_conv)
    return model


def load_model(model, model_path, optimizer=None, resume=False,
               lr=None, lr_step=None):
    # start_epoch = 0
    checkpoint = torch.load(model_path, map_location=lambda storage, loc: storage)
    print('loaded {}, epoch {}'.format(model_path, checkpoint['epoch']))
    state_dict_ = checkpoint['state_dict']
    state_dict = {}

    # convert data_parallal to model
    for k in state_dict_:
        if k.startswith('module') and not k.startswith('module_list'):
            state_dict[k[7:]] = state_dict_[k]
        else:
            state_dict[k] = state_dict_[k]
    model_state_dict = model.state_dict()

    # check loaded parameters and created model parameters
    msg = 'If you see this, your model does not fully load the ' + \
          'pre-trained weight. Please make sure ' + \
          'you have correctly specified --arch xxx ' + \
          'or set the correct --num_classes for your own dataset.'
    for k in state_dict:
        if k in model_state_dict:
            if state_dict[k].shape != model_state_dict[k].shape:
                print('Skip loading parameter {}, required shape{}, ' \
                      'loaded shape{}. {}'.format(
                    k, model_state_dict[k].shape, state_dict[k].shape, msg))
                state_dict[k] = model_state_dict[k]
        else:
            print('Drop parameter {}.'.format(k) + msg)
    for k in model_state_dict:
        if not (k in state_dict):
            print('No param {}.'.format(k) + msg)
            state_dict[k] = model_state_dict[k]
    model.load_state_dict(state_dict, strict=False)

    # resume optimizer parameters
    if optimizer is not None and resume:
        if 'optimizer' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer'])
            start_epoch = checkpoint['epoch']
            start_lr = lr
            for step in lr_step:
                if start_epoch >= step:
                    start_lr *= 0.1
            for param_group in optimizer.param_groups:
                param_group['lr'] = start_lr
            print('Resumed optimizer with start lr', start_lr)
        else:
            print('No optimizer parameters in checkpoint.')
    if optimizer is not None:
        return model, optimizer, start_epoch
    else:
        return model


def save_model(path, epoch, model, optimizer=None):
    if isinstance(model, torch.nn.DataParallel):
        state_dict = model.module.state_dict()
    else:
        state_dict = model.state_dict()
    data = {'epoch': epoch,
            'state_dict': state_dict}
    if not (optimizer is None):
        data['optimizer'] = optimizer.state_dict()
    torch.save(data, path)


def test_dlaserg():
    print("=== DLASeg 模块测试 ===")
    
    # 创建模型
    model = CASTFA({'hm': 1, 'wh': 2, 'reg': 2}, 128, 256)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    print("✓ 模型初始化成功")
    
    # 测试输入: [B, C, T, H, W]
    batch_size, channels, seq_len, height, width = 2, 3, 5, 512, 512
    test_input = torch.randn(batch_size, channels, seq_len, height, width).to(device)
    print(f"✓ 输入张量形状: {test_input.shape}")
    
    # 测试1: 训练模式前向传播
    model.train()
    with torch.no_grad():
        output_train = model(test_input)
    print(f"✓ 训练模式前向传播成功")
    # print(f"  Spatial feature shape: {output_train['spatial'].shape}")
    # if output_train['temporal'] is not None:
    #     print(f"  Temporal feature shape: {output_train['temporal'].shape}")
    
    # 测试2: 推理模式前向传播
    # 测试输入: [B, C, T, H, W]
    batch_size, channels, seq_len, height, width = 2, 3, 5, 1024, 1024
    test_input = torch.randn(batch_size, channels, seq_len, height, width).to(device)
    print(f"✓ 输入张量形状: {test_input.shape}")

    with torch.no_grad():
        model.eval()
        output_eval = model(test_input)
    print(f"✓ 推理模式前向传播成功")
    
    # 测试3: 模式切换验证
    assert not next(model.rnn_clone.parameters()).requires_grad, "rnn_clone 应在eval模式冻结"
    print("✓ 模式切换验证通过 (rnn_clone 参数冻结)")
    
    # 测试4: 梯度检查 (简化版)
    model.train()
    output = model(test_input)
    loss = output['spatial'].mean()
    if output['temporal'] is not None:
        loss += output['temporal'].mean()
    loss.backward()
    grad_exists = any(p.grad is not None for p in model.parameters() if p.requires_grad)
    print(f"✓ 梯度计算验证: {'通过' if grad_exists else '失败'}")
    
    # 测试5: 不同分辨率输入
    small_input = torch.randn(1, 3, 2, 128, 128).to(device)
    with torch.no_grad():
        _ = model(small_input)
    print("✓ 多尺度输入测试通过 (128x128)")
    
    print("\n=== 所有测试通过 ===")

if __name__ == "__main__":
    test_dlaserg()