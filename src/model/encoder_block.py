import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict

#src imports
from src.model.conv_block import ConvBlocks

class EncoderBlock(nn.Module):
    """
    One encoder stage: DoubleConv followed by MaxPool.
    Returns the feature map before pooling (for skip connection) and the pooled output.
    """
    def __init__(self, in_channels:int, out_channels:int):
        super().__init__()
        self.conv_block = ConvBlocks(in_channels, out_channels)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
    def forward(self,x):
        features = self.conv_block(x)
        pooled = self.pool(features)
        return features, pooled
    
    