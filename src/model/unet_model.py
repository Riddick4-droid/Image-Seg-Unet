import torch 
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict

#src
from src.model.conv_block import ConvBlocks
from src.model.decoder_block import DecoderBlock
from src.model.encoder_block import EncoderBlock
from src.utils.logger import get_logger
from src.utils.utils import load_config
from src.exceptions import ProjectException

logger = get_logger(__name__)

class UNetCustom(nn.Module):
    """
    U‑Net for image segmentation.
    Configurable input channels, number of classes, and base filter count.
    """
    def __init__(self, n_channels:int=3, n_classes:int=1, base_filters:int=64):
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes

        #encoder
        self.enc1 = EncoderBlock(self.n_channels, base_filters)
        self.enc2 = EncoderBlock(base_filters, base_filters*2)
        self.enc3 = EncoderBlock(base_filters*2, base_filters*4)
        self.enc4 = EncoderBlock(base_filters*4, base_filters*8)

        #bottleneck
        self.bottleneck = ConvBlocks(base_filters*8, base_filters*16)

        #Decoder (expansion occurs here)
        self.dec4 = DecoderBlock(base_filters*16, base_filters*8, base_filters*8)
        self.dec3 = DecoderBlock(base_filters*8, base_filters*4, base_filters*4)
        self.dec2 = DecoderBlock(base_filters*4, base_filters*2, base_filters*2)
        self.dec1 = DecoderBlock(base_filters*2, base_filters, base_filters)

        # Final 1x1 convolution to desired number of classes (output logits)
        self.out_conv = nn.Conv2d(base_filters, self.n_classes, kernel_size=1)

        #initialize random weights
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity='relu') #mode: either 'fan_in' (default) or 'fan_out'. Choosing 'fan_in'preserves the magnitude of the variance of the weights in the forward pass. Choosing 'fan_out' preserves the magnitudes in the backwards pass.
                if m.bias is not None:
                    nn.init.constant_(m.bias,0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight,1) #fill the tensor for batchnorm with 1s
                nn.init.constant_(m.bias, 0) #fill the bias tensor with 0s
    def forward(self,x):
        #encoder
        sk1, x = self.enc1(x)
        sk2,x = self.enc2(x)
        sk3, x = self.enc3(x)
        sk4, x = self.enc4(x)

        #bottleneck
        x = self.bottleneck(x)

        #decoder with skip connections
        x = self.dec4(x,sk4)
        x = self.dec3(x, sk3)
        x = self.dec2(x,sk2)
        x = self.dec1(x,sk1)

        #final conv for desired number of classes
        return self.out_conv(x)
    

#quickshape test
if __name__ == "__main__":
    device = torch.device("cpu")
    model = UNetCustom(n_channels=3, n_classes=1, base_filters=64).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"unet built with {total_params:,} parameters")

    #dummy image
    dummy = torch.randn(2,3,256,256).to(device)
    with torch.no_grad():
        out = model(dummy)
    expected_shape = (2,1,256,256)
    if out.shape != expected_shape:
        raise ProjectException(f"Output shape mismatch: got {out.shape}, expected {expected_shape}")
    logger.info(f"forward oass successful. output shape: {out.shape}")
    print(f"✅ U‑Net model works. Output shape: {out.shape}")