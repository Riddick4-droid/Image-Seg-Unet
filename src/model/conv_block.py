import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict


class ConvBlocks(nn.Module):
    """
    Two sequential Conv2d‑BatchNorm‑ReLU layers.
    Used in both encoder and decoder.
    """
    def __init__(self, in_channels:int, out_channels:int):
        super().__init__()
        self.conv = nn.Sequential(
            OrderedDict([
                #first block
                ("conv1", nn.Conv2d(in_channels, out_channels, kernel_size=3,padding=1,bias=False)),
                ("bn1", nn.BatchNorm2d(out_channels)),
                ("relu1",nn.ReLU(inplace=True)),

                #second block

                ("conv2", nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)),
                ("bn2", nn.BatchNorm2d(out_channels)),
                ("relu2", nn.ReLU(inplace=True)),

                #third block
                ("conv3", nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)),
                ("bn3", nn.BatchNorm2d(out_channels)),
                ("relu3", nn.ReLU(inplace=True)),

                #YOU CAN ADD MORE 
            ])
        )
    def forward(self,x):
        return self.conv(x)