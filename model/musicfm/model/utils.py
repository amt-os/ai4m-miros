import torch
from torch import nn
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class TemporalUpsample(nn.Module):
    def __init__(self, 
                 input_dim=1024, 
                 hidden_dim=768, 
                 output_dim=512):
        super(TemporalUpsample, self).__init__()
        
        # First upsampling:
        # T -> 2T with kernel_size=5
        # We'll set padding=2, output_padding=1 so it exactly doubles.
        self.upsample1 = nn.ConvTranspose1d(
            in_channels=input_dim,
            out_channels=hidden_dim,
            kernel_size=5,
            stride=2,
            padding=2,
            output_padding=1
        )
        #self.act = nn.SiLU()
        # Second upsampling:
        # 2T -> 4T with kernel_size=3
        # Again, padding=1, output_padding=1 ensures a 2x expansion.
        self.upsample2 = nn.ConvTranspose1d(
            in_channels=hidden_dim,
            out_channels=output_dim,
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1
        )

    def forward(self, x):
        """
        x shape: [B, T, input_dim]
        output:  [B, 4T, output_dim]
        """
        # Switch to [B, input_dim, T] for ConvTranspose1d
        x = x.transpose(1, 2)  # [B, 1024, T]

        # 1st upsampling: T -> 2T
        x = self.upsample1(x)  # [B, 768, 2T]

        #x = self.act(x)
        # 2nd upsampling: 2T -> 4T
        x = self.upsample2(x)  # [B, 512, 4T]

        # Switch back to [B, 4T, output_dim]
        x = x.transpose(1, 2)
        return x

# # Example usage
# temporal_expansion = TemporalUpsample(input_dim=1024, output_dim=512)
# decoder_output = torch.randn(16, 137, 1024)  # Example input tensor [B=16, T=10, D=1024]
# expanded_output = temporal_expansion(decoder_output)  # Shape: [16, 20, 512]
# print(expanded_output.shape)

def get_feat_length(input_frames):
    def normal_round(n):
        if n - math.floor(n) < 0.5:
            return math.floor(n)
        return math.ceil(n)
    # Resample
    resampled_frames = input_frames * 24000 / 16000
    
    # Spectrogram temporal frames (with padding)
    spec_frames = resampled_frames / 240

    # Downsampling
    final_seq_len = normal_round(spec_frames / 4) * 4

    return final_seq_len 


