from torch import nn

from .cga1 import SpatialAttention, ChannelAttention, PixelAttention


class CGAFusion(nn.Module):
    def __init__(self, ):
        super(CGAFusion, self).__init__()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, y):
        initial = x + y
        pattn2 = self.sigmoid(initial)
        result = initial + pattn2 * x + (1 - pattn2) * y
        return result