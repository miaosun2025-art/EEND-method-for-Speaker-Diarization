import torch
from torch import nn
from einops.layers.torch import Rearrange


class SpatialAttention(nn.Module):
    def __init__(self):
        super(SpatialAttention, self).__init__()
        self.sa = nn.Conv1d(1, 1, kernel_size=3, padding=(3 - 1) // 2, bias=False)

    def forward(self, x):
        x_avg = torch.mean(x, dim=1, keepdim=True)
        x_max, _ = torch.max(x, dim=1, keepdim=True)
        x2 = torch.concat([x_avg, x_max], dim=1)
        sattn = self.sa(x2.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        return sattn


class ChannelAttention(nn.Module):
    def __init__(self,  k_size):
        super(ChannelAttention, self).__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.ca = nn.Sequential(
            # nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False),
            nn.ReLU(inplace=True),
            # nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False),
        )

    def forward(self, x):
        x_gap = self.gap(x)
        cattn = self.ca(x_gap.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        return cattn

    
class PixelAttention(nn.Module):
    def __init__(self, k_size):
        super(PixelAttention, self).__init__()
        self.pa2 = nn.Conv1d(2, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, pattn1):
        B, T, F,  = x.shape
        x = x.unsqueeze(dim=2) # B, T, 1, F
        pattn1 = pattn1.unsqueeze(dim=2) # B, T, 1, F
        x2 = torch.cat([x, pattn1], dim=2) # B, T, 2, F
        x2 = Rearrange('b t c f -> b (t c) f')(x2)
        pattn2 = self.pa2(x2.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        pattn2 = self.sigmoid(pattn2)
        return pattn2