# Copyright (c) 2021 Nippon Telegraph and Telephone corporation (NTT).
# All rights reserved

import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.optim.lr_scheduler import _LRScheduler


class NoamScheduler(_LRScheduler):
    """ learning rate scheduler used in the transformer
    See https://arxiv.org/pdf/1706.03762.pdf
    lrate = d_model**(-0.5) * \
            min(step_num**(-0.5), step_num*warmup_steps**(-1.5))
    Scaling factor is implemented as in
        http://nlp.seas.harvard.edu/2018/04/03/attention.html#optimizer
    """

    def __init__(
            self, optimizer, d_model, warmup_steps, tot_step, scale,
            last_epoch=-1
            ):
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.tot_step = tot_step
        self.scale = scale
        super(NoamScheduler, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        self.last_epoch = max(1, self.last_epoch)
        step_num = self.last_epoch
        val = self.scale * self.d_model ** (-0.5) * \
            min(step_num ** (-0.5), step_num * self.warmup_steps ** (-1.5))

        return [base_lr / base_lr * val for base_lr in self.base_lrs]


class MultiHeadSelfAttention(nn.Module):
    """ Multi head "self" attention layer
    """

    def __init__(self, n_units, h=8, dropout_rate=0.1):
        super(MultiHeadSelfAttention, self).__init__()
        self.linearQ = nn.Linear(n_units, n_units)
        self.linearK = nn.Linear(n_units, n_units)
        self.linearV = nn.Linear(n_units, n_units)
        self.linearO = nn.Linear(n_units, n_units)
        self.d_k = n_units // h
        self.h = h
        self.dropout = nn.Dropout(p=dropout_rate)
        # attention for plot
        self.att = None

    def forward(self, x, batch_size):
        # x: (BT, F)
        q = self.linearQ(x).reshape(batch_size, -1, self.h, self.d_k)
        k = self.linearK(x).reshape(batch_size, -1, self.h, self.d_k)
        v = self.linearV(x).reshape(batch_size, -1, self.h, self.d_k)

        scores = torch.matmul(
                 q.transpose(1, 2), k.permute(0, 2, 3, 1)) / np.sqrt(self.d_k)
        # scores: (B, h, T, T) = (B, h, T, d_k) x (B, h, d_k, T)
        self.att = F.softmax(scores, dim=3)
        p_att = self.dropout(self.att)
        x = torch.matmul(p_att, v.transpose(1, 2))
        x = x.transpose(1, 2).reshape(-1, self.h * self.d_k)

        return self.linearO(x)


class PositionwiseFeedForward(nn.Module):
    """ Positionwise feed-forward layer
    """

    def __init__(self, n_units, d_units, dropout_rate):
        super(PositionwiseFeedForward, self).__init__()
        self.linear1 = nn.Linear(n_units, d_units)
        self.linear2 = nn.Linear(d_units, n_units)
        self.dropout = nn.Dropout(p=dropout_rate)

    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


class PositionalEncoding(nn.Module):
    """ Positional encoding function
    """

    def __init__(self, n_units, dropout_rate, max_len):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout_rate)
        positions = np.arange(0, max_len, dtype='f')[:, None]
        dens = np.exp(
            np.arange(0, n_units, 2, dtype='f') * -(np.log(10000.) / n_units))
        self.enc = np.zeros((max_len, n_units), dtype='f')
        self.enc[:, ::2] = np.sin(positions * dens)
        self.enc[:, 1::2] = np.cos(positions * dens)
        self.scale = np.sqrt(n_units)

    def forward(self, x):
        x = x * self.scale + self.xp.array(self.enc[:, :x.shape[1]])
        return self.dropout(x)


class MobiVari1(nn.Module):  # MobileNet v1 Variants for 1D features
    def __init__(self, n_units, kernel_size, stride, act=nn.LeakyReLU):
        super(MobiVari1, self).__init__()
        self.dim = n_units  # 这里 dim 表示频域特征的维度 F
        self.kernel_size = kernel_size
        self.out_dim = n_units

        # 修改为 1D 卷积, 处理时间步 T
        self.dw_conv = nn.Conv1d(n_units, n_units, kernel_size, stride, kernel_size // 2, groups=dim)
        self.pw_conv = nn.Conv1d(n_units, n_units, 1, 1, 0)
        self.act = act()

    def forward(self, x):
        # 假设 x 形状为 (B, T, F)
        # 首先将其转置为 (B, F, T) 以适应 1D 卷积的输入
        x = x.transpose(1, 2)  # 将 (B, T, F) 转换为 (B, F, T)

        # 深度卷积和逐点卷积
        out = self.act(self.pw_conv(self.act(self.dw_conv(x)) + x))

        # 如果输入维度等于输出维度，使用残差连接
        out = out + x if self.dim == self.out_dim else out

        # 将维度还原回 (B, T, F)
        out = out.transpose(1, 2)
        return out

    def flops(self, resolutions):
        T = resolutions  # 时间步长
        flops = T * self.kernel_size * self.dim + T * 1 * self.dim * self.out_dim  # self.dw_conv + self.pw_conv
        return flops


class TransformerEncoder(nn.Module):
    def __init__(self, idim, n_layers, n_units,
                 e_units=2048, h=8, dropout_rate=0.1):
        super(TransformerEncoder, self).__init__()
        self.linear_in = nn.Linear(idim, n_units)
        self.lnorm_in = nn.LayerNorm(n_units)
        self.pos_enc = PositionalEncoding(n_units, dropout_rate, 5000)
        self.n_layers = n_layers
        self.dropout = nn.Dropout(p=dropout_rate)
        for i in range(n_layers):
            setattr(self, '{}{:d}'.format("lnorm1_", i),
                    nn.LayerNorm(n_units))
            setattr(self, '{}{:d}'.format("self_att_", i),
                    MultiHeadSelfAttention(n_units, h, dropout_rate))
            setattr(self, '{}{:d}'.format("lnorm2_", i),
                    nn.LayerNorm(n_units))
            setattr(self, '{}{:d}'.format("ff_", i),
                    PositionwiseFeedForward(n_units, e_units, dropout_rate))
        self.lnorm_out = nn.LayerNorm(n_units)
        self.mobivari = MobiVari1(n_units, 3, 1, act,)
    def forward(self, x):
        # x: (B, T, F) ... batch, time, (mel)freq
        x = self.mobivari(x)
        BT_size = x.shape[0] * x.shape[1]
        # e: (BT, F)
        e = self.linear_in(x.reshape(BT_size, -1))
        # Encoder stack
        for i in range(self.n_layers):
            # layer normalization
            e = getattr(self, '{}{:d}'.format("lnorm1_", i))(e)
            # self-attention
            s = getattr(self, '{}{:d}'.format("self_att_", i))(e, x.shape[0])
            # residual

            e = e + self.dropout(s)
            # layer normalization
            e = getattr(self, '{}{:d}'.format("lnorm2_", i))(e)
            # positionwise feed-forward
            s = getattr(self, '{}{:d}'.format("ff_", i))(e)
            # residual
            e = e + self.dropout(s)
        # final layer normalization
        # output: (BT, F)
        return self.lnorm_out(e)
