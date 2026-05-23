import torch 
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict

#src
from src.model.conv_block import ConvBlocks
from src.model.encoder_block import EncoderBlock

class DecoderBlock(nn.Module):
    """
    One decoder stage: transposed convolution up‑sampling,
    concatenation with skip features, then DoubleConv.
    """
    def __init__(self, in_channels:int, out_channels:int, skip_channels:int):
        """
        Args:
            in_channels:  number of channels coming from previous layer
            out_channels: desired number of output channels (same as skip_channels)
            skip_channels: number of channels in the skip connection
        """
        super().__init__()
        self.upconv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv_block = ConvBlocks(out_channels + skip_channels, out_channels)
    def forward(self, x, skip_features):
        x = self.upconv(x)
        # if sizes don't match (due to odd dimensions), we want to crop skip_features
        if x.shape[2:] != skip_features.shape[2:]:
            skip_features = F.interpolate(skip_features, size=x.shape[2:], mode="bilinear", align_corners=True)
        x = torch.cat([x, skip_features], dim=1) #channel concatenations
        x = self.conv_block(x)
        return x