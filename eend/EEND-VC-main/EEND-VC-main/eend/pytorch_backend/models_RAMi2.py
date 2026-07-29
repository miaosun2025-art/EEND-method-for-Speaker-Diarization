# Copyright (c) 2021 Nippon Telegraph and Telephone corporation (NTT).
# All rights reserved

import sys
import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
from collections import OrderedDict
from itertools import permutations
from eend.pytorch_backend.transformer import TransformerEncoder
import padertorch as pt

from .eca_module import eca_layer


"""
P: number of permutation
T: number of frames
C: number of speakers (classes)
B: mini-batch size
"""

def batch_pit_loss(outputs, labels, ilens=None):
    """ calculate the batch pit loss parallelly
    Args:
        outputs (torch.Tensor): B x T x C
        labels (torch.Tensor): B x T x C
        ilens (torch.Tensor): B
    Returns:
        perm (torch.Tensor): permutation for outputs (Batch, num_spk)
        loss
    """

    if ilens is None:
        mask, scale = 1.0, outputs.shape[1]
    else:
        scale = torch.unsqueeze(torch.LongTensor(ilens), 1).to(outputs.device)
        mask = outputs.new_zeros(outputs.size()[:-1])
        for i, chunk_len in enumerate(ilens):
            mask[i, :chunk_len] += 1.0
    mask /= scale

    def loss_func(output, label):
        return torch.sum(F.binary_cross_entropy_with_logits(output, label, reduction='none') * mask, dim=-1)

    def pair_loss(outputs, labels, permutation):
        return sum([loss_func(outputs[:,:,s], labels[:,:,t]) for s, t in enumerate(permutation)]) / len(permutation)

    device = outputs.device
    num_spk = outputs.shape[-1]
    all_permutations = list(permutations(range(num_spk)))
    losses = torch.stack([pair_loss(outputs, labels, p) for p in all_permutations], dim=1)
    loss, perm = torch.min(losses, dim=1)
    perm = torch.index_select(torch.tensor(all_permutations, device=device, dtype=torch.long), 0, perm)
    return torch.mean(loss), perm


def fix_state_dict(state_dict):
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        if k.startswith('module.'):
            # remove 'module.' of DataParallel
            k = k[7:]
        if k.startswith('net.'):
            # remove 'net.' of PadertorchModel
            k = k[4:]
        new_state_dict[k] = v
    return new_state_dict


class PadertorchModel(pt.base.Model):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, inputs):
        xs = inputs[0]
        ys, spksvecs = self.net(xs)

        return dict(prediction=ys, spksvecs=spksvecs)

    def review(self, inputs, outputs):
        ys = outputs["prediction"]
        spksvecs = outputs["spksvecs"]
        ts = inputs[1]
        ss = inputs[2]
        ns = inputs[3]
        ilens = inputs[4]
        ilens = [ilen.item() for ilen in ilens]

        pit_loss, sigmas = batch_pit_loss(ys, ts, ilens)
        if pit_loss.requires_grad:
            spk_loss = self.batch_spk_loss(
                    spksvecs, ys, ts, ss, sigmas, ns, ilens)
        else:
            spk_loss = torch.tensor(0.0).to(pit_loss.device)

        alpha = torch.clamp(self.net.alpha, min=sys.float_info.epsilon)

        return pt.summary.review_dict(
                losses={'pit_loss': pit_loss, 'spk_loss': spk_loss},
                scalars={'alpha': alpha})

    def batch_spk_loss(self, spksvecs, ys, ts, ss, sigmas, ns, ilens):
        '''
        spksvecs (List[torch.Tensor, ...]): [B x T x emb_dim, ...]
        ys (torch.Tensor): B x T x 3
        ts (torch.Tensor): B x T x 3
        ss (torch.Tensor): B x 3
        sigmas (torch.Tensor): B x 3
        ns (torch.Tensor): B x total_spk_num x 1
        ilens (List): B
        '''
        chunk_spk_num = len(spksvecs)  # 3

        len_mask = ys.new_zeros((ys.size()[:-1]))  # B x T
        for i, len_val in enumerate(ilens):
            len_mask[i,:len_val] += 1.0
        ts = ts * len_mask.unsqueeze(-1)
        len_mask = len_mask.repeat((chunk_spk_num, 1))  # B*3 x T

        spk_vecs = torch.cat(spksvecs, dim=0)  # B*3 x T x emb_dim
        # Normalize speaker vectors before weighted average
        spk_vecs = F.normalize(spk_vecs, dim=-1)

        ys = torch.permute(torch.sigmoid(ys), dims=(2, 0, 1))  # 3 x B x T
        ys = ys.reshape(-1, ys.shape[-1]).unsqueeze(-1)  # B*3 x T x 1

        weight_spk_vec = ys * spk_vecs  # B*3 x T x emb_dim
        weight_spk_vec *= len_mask.unsqueeze(-1)
        sum_spk_vec = torch.sum(weight_spk_vec, dim=1)  # B*3 x emb_dim
        norm_spk_vec = F.normalize(sum_spk_vec, dim=1)

        embeds = F.normalize(self.net.embed(ns[0]).squeeze(), dim=1)  # total_spk_num x emb_dim
        dist = torch.cdist(norm_spk_vec, embeds)  # B*3 x total_spk_num
        logits = -1.0 * torch.add(torch.clamp(self.net.alpha, min=sys.float_info.epsilon) * torch.pow(dist, 2), self.net.beta)
        label = torch.gather(ss, 1, sigmas).transpose(0, 1).reshape(-1, 1).squeeze()  # B*3
        label[label==-1] = 0
        valid_spk_mask = torch.gather(torch.sum(ts, dim=1), 1, sigmas).transpose(0, 1)  # 3 x B
        valid_spk_mask = (torch.flatten(valid_spk_mask) > 0).float()  # B*3

        valid_spk_loss_num = torch.sum(valid_spk_mask).item()
        if valid_spk_loss_num > 0:
            # uncomment the line below, nly divide the number of samples contain speakers
            # loss = F.cross_entropy(logits, label, reduction='none') * valid_spk_mask / valid_spk_loss_num
            # uncomment the line below, the loss result is same as batch_spk_loss
            loss = F.cross_entropy(logits, label, reduction='none') * valid_spk_mask / valid_spk_mask.shape[0]
            return torch.sum(loss)
        else:
            return torch.tensor(0.0).to(ys.device)


import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import LayerNorm


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DepthwiseSeparableConv, self).__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class WindowSelfAttention(nn.Module):
    def __init__(self, dim, num_heads, window_size=8):
        super(WindowSelfAttention, self).__init__()
        self.window_size = window_size
        self.attn = nn.MultiheadAttention(dim, num_heads)

    def forward(self, x):
        B, T, C = x.size()
        x = x.permute(1, 0, 2)  # (T, B, C)
        x, _ = self.attn(x, x, x)
        return x.permute(1, 0, 2)  # (B, T, C)


class DRAMiTransformerBlock(nn.Module):
    def __init__(self, dim, num_heads):
        super(DRAMiTransformerBlock, self).__init__()
        self.attn = WindowSelfAttention(dim, num_heads, window_size=8)
        self.ffn = DepthwiseSeparableConv(dim, dim)
        self.norm1 = LayerNorm(dim)
        self.norm2 = LayerNorm(dim)

    def forward(self, x):
        attn_out = self.attn(x)
        x = x + attn_out  # 残差连接
        x = self.norm1(x)
        ffn_out = self.ffn(x)
        return x + ffn_out  # 残差连接


import torch
import torch.nn as nn
import torch.nn.functional as F


class AudioEncoderStage(nn.Module):
    def __init__(self, depth, dim, num_head, chsa_head_ratio, window_size=8, head_dim=None,
                 qkv_bias=True, mv_ver=1, hidden_ratio=2.0, act_layer=nn.GELU, norm_layer=nn.LayerNorm,
                 attn_drop=0.0, proj_drop=0.0, drop_path=0.0, helper=True, mv_act=nn.LeakyReLU):
        super(AudioEncoderStage, self).__init__()

        self.depth = depth
        self.dim = dim
        self.num_head = num_head
        self.window_size = window_size
        shift = window_size // 2

        self.blocks = nn.ModuleList()
        for d in range(depth):
            self.blocks.add_module(f'block{d}', DRAMiTransformer(dim, num_head, chsa_head_ratio,
                                                                 window_size, 0 if d % 2 == 0 else shift, head_dim,
                                                                 qkv_bias, mv_ver, hidden_ratio, act_layer, norm_layer,
                                                                 attn_drop, proj_drop, drop_path, helper, mv_act))

    def forward(self, x):
        sp, ch = None, None
        for i, blk in enumerate(self.blocks):
            x, sp, ch, attn = blk(x, sp, ch)
            sp, ch = (None, None) if (sp.size(1) == 0 or ch.size(1) == 0) else (sp, ch)  # pure SPSA or CHSA
        return x, attn

    def flops(self, resolutions):
        flops = 0
        for blk in self.blocks:
            flops += blk.flops(resolutions)
        return flops


class AudioDownsizing(nn.Module):
    """ Audio Patch Merging Layer. """

    def __init__(self, dim, downsample_dim=None, norm_layer=nn.LayerNorm, mv_ver=1, mv_act=nn.LeakyReLU,
                 exp_factor=1.2, expand_groups=4):
        super(AudioDownsizing, self).__init__()
        self.dim = dim
        self.downsample_dim = downsample_dim or dim
        self.norm = norm_layer(4 * dim)
        if mv_ver == 1:
            self.reduction = MobiVari1(4 * dim, 3, 1, act=mv_act, out_dim=self.downsample_dim)
        elif mv_ver == 2:
            self.reduction = MobiVari2(4 * dim, 3, 1, act=mv_act, out_dim=self.downsample_dim, exp_factor=exp_factor,
                                       expand_groups=expand_groups)

    def forward(self, x):
        B, C, H, W = x.size()

        # Concat 2x2 (适用于频谱图的拼接)
        x0 = x[:, :, 0::2, 0::2]  # top-left
        x1 = x[:, :, 0::2, 1::2]  # top-right
        x2 = x[:, :, 1::2, 0::2]  # bottom-left
        x3 = x[:, :, 1::2, 1::2]  # bottom-right
        x = torch.cat([x0, x1, x2, x3], dim=1)  # [B, 4C, H/2, W/2]
        return self.reduction(self.norm(x))  # [B, C, H/2, W/2]

    def flops(self, resolutions):
        H, W = resolutions
        flops = self.norm.flops((H // 2, W // 2)) + self.reduction.flops((H // 2, W // 2))
        return flops


class Bottleneck(nn.Module):
    def __init__(self, dim, num_stages, act_layer=nn.GELU, norm_layer=ReshapeLayerNorm, mv_ver=1, mv_act=nn.LeakyReLU,
                 exp_factor=1.2, expand_groups=4):
        super(Bottleneck, self).__init__()

        self.dim = dim
        self.cat_dim = sum([dim // (4 ** x) for x in range(num_stages)])
        if mv_ver == 1:
            self.mobivari = MobiVari1(self.cat_dim, 3, 1, act=mv_act, out_dim=dim)
        elif mv_ver == 2:
            self.mobivari = MobiVari2(self.cat_dim, 3, 1, act=mv_act, out_dim=dim, exp_factor=2., expand_groups=1)
        self.act = act_layer()
        self.norm = norm_layer(dim)

    def shallow_down(self, x, r):
        for _ in range(r):
            x = F.max_pool2d(x, 2)
        return F.leaky_relu(x)

    def forward(self, x_list):
        xs = x_list[0]
        new_x = []
        for i in range(len(x_list[1:])):
            x_ = x_list[i + 1] + self.shallow_down(xs, i)
            new_x.append(F.pixel_shuffle(x_, 2 ** i))
        new_x = self.norm(self.mobivari(torch.cat(new_x, dim=1)))
        return new_x

    def flops(self, resolutions):
        H, W = resolutions
        flops = 0
        # self.shallow_down (iterative max-pool)
        flops += (H // 2) * (W // 2) * 2 * 2 * self.dim  # shallow-down into stage2 output (iter1)
        flops += (H // 2) * (W // 2) * 2 * 2 * self.dim  # shallow-down into stage3 output (iter1)
        flops += (H // 4) * (W // 4) * 2 * 2 * self.dim  # shallow-down into stage3 output (iter2)
        flops += self.mobivari.flops((H, W))
        flops += self.norm.flops((H, W))
        return flops


class AudioRAMiT(nn.Module):
    def __init__(self, in_chans=1, dim=64, depths=(6, 4, 4, 6), num_heads=(4, 4, 4, 4), window_size=8,
                 qkv_bias=True, hidden_ratio=2.0, mv_ver=1, exp_factor=1.2, expand_groups=4, act_layer=nn.GELU,
                 norm_layer=nn.LayerNorm, tail_mv=2, target_mode='speech', attn_drop=0.0, proj_drop=0.0,
                 drop_path=0.0, helper=True, mv_act=nn.LeakyReLU, **kwargs):
        super(AudioRAMiT, self).__init__()
        self.in_chans = in_chans
        self.dim = dim
        self.depths = depths
        self.num_heads = num_heads
        self.window_size = window_size
        self.hidden_ratio = hidden_ratio
        self.qkv_bias = qkv_bias
        self.act_layer = act_layer
        self.norm_layer = norm_layer

        # Shallow feature extraction from audio (can be Mel-spectrogram)
        self.shallow = nn.Conv2d(in_chans, dim, kernel_size=3, stride=1, padding=1)

        # Encoder stages (multi-head attention + window-based)
        self.stage1 = EncoderStage(depths[0], dim, num_heads[0], window_size, qkv_bias)
        self.down1 = Downsizing(dim, dim)
        self.stage2 = EncoderStage(depths[1], dim, num_heads[1], window_size, qkv_bias)
        self.down2 = Downsizing(dim, dim)
        self.stage3 = EncoderStage(depths[2], dim, num_heads[2], window_size, qkv_bias)

        # Bottleneck to fuse multi-level features
        self.bottleneck = Bottleneck(dim)

        # Output projection for speech tasks
        self.to_target = nn.Conv2d(dim, 1, kernel_size=1)  # Example: speech enhancement or segmentation

    def forward(self, x):
        B, C, H, W = x.size()
        x = self.shallow(x)  # Shallow feature extraction
        o1 = self.stage1(x)
        o1 = self.down1(o1)
        o2 = self.stage2(o1)
        o2 = self.down2(o2)
        o3 = self.stage3(o2)
        bottleneck_output = self.bottleneck(o3)
        out = self.to_target(bottleneck_output)
        return out


class TransformerDiarizationWithRAMiT(nn.Module):
    def __init__(self,
                 n_speakers,
                 in_size,
                 n_units,
                 n_heads,
                 n_layers,
                 dropout_rate,
                 all_n_speakers,
                 d):
        super(TransformerDiarizationWithRAMiT, self).__init__()

        # Use RAMiT as feature extractor for audio
        self.ramit = AudioRAMiT(in_chans=1, dim=n_units)

        # Transformer layers for diarization
        self.enc = TransformerEncoder(
            in_size, n_layers, n_units, h=n_heads, dropout_rate=dropout_rate)

        self.linear = nn.Linear(n_units, n_speakers)

        for i in range(n_speakers):
            setattr(self, '{}{:d}'.format("linear", i), nn.Linear(n_units, d))

        self.n_speakers = n_speakers
        self.embed = nn.Embedding(all_n_speakers, d)
        self.alpha = nn.Parameter(torch.rand(1)[0] + torch.Tensor([0.5])[0])
        self.beta = nn.Parameter(torch.rand(1)[0] + torch.Tensor([0.5])[0])

    def modify_emb(self, weight):
        self.embed = nn.Embedding.from_pretrained(weight)

    def forward(self, xs):
        xs = nn.utils.rnn.pad_sequence(xs, padding_value=-1, batch_first=True)
        pad_shape = xs.shape

        # Pass the input through the RAMiT audio feature extractor
        xs = xs.unsqueeze(1)  # Add channel dimension for RAMiT
        features = self.ramit(xs)

        # Apply Transformer encoding to extracted features
        emb = self.enc(features)

        ys = self.linear(emb)
        ys = ys.reshape(pad_shape[0], pad_shape[1], -1)

        spksvecs = []
        for i in range(self.n_speakers):
            spkivecs = getattr(self, '{}{:d}'.format("linear", i))(emb)
            spkivecs = spkivecs.reshape(pad_shape[0], pad_shape[1], -1)
            spksvecs.append(spkivecs)

        return ys, spksvecs

    def batch_estimate(self, xs):
        out = self(xs)
        ys = out[0]
        spksvecs = out[1]
        spksvecs = list(zip(*spksvecs))
        outputs = [self.estimate(spksvec, y) for spksvec, y in zip(spksvecs, ys)]
        outputs = list(zip(*outputs))

        return outputs

    def estimate(self, spksvec, y):
        outputs = []
        z = torch.sigmoid(y.transpose(1, 0))

        outputs.append(z.transpose(1, 0))
        for spkid, spkvec in enumerate(spksvec):
            norm_spkvec_inv = 1.0 / torch.norm(spkvec, dim=1)
            spkvec = torch.mul(
                spkvec.transpose(1, 0), norm_spkvec_inv
            ).transpose(1, 0)
            wavg_spkvec = torch.mul(
                spkvec.transpose(1, 0), z[spkid]
            ).transpose(1, 0)
            sum_wavg_spkvec = torch.sum(wavg_spkvec, dim=0)
            nmz_wavg_spkvec = sum_wavg_spkvec / torch.norm(sum_wavg_spkvec)
            outputs.append(nmz_wavg_spkvec)

        return outputs

