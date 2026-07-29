from torch import nn

from .cga import SpatialAttention, ChannelAttention, PixelAttention


class CGAFusion(nn.Module):
    def __init__(self, ):
        super(CGAFusion, self).__init__()
        # self.sa = SpatialAttention()
        # self.ca = ChannelAttention(dim, reduction)
        # self.pa = PixelAttention(dim)
        self.conv = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, y):
        initial = x + y
        # cattn = self.ca(initial)
        # sattn = self.sa(initial)
        # pattn1 = sattn + cattn
        # pattn2 = self.sigmoid(self.pa(initial, pattn1))
        pattn2 = self.sigmoid(initial)
        result = initial + pattn2 * x + (1 - pattn2) * y
        result = self.conv(result)
        return result