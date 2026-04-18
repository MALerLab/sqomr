from typing import Union
import math

import numpy as np

import torch
from torch import nn
import torch.nn.functional as F

from transformers import ConvNextConfig, ConvNextModel
from x_transformers import Encoder

from .layers import TFConv2d, TFConv2dZeusOpt, ResNetLike, ResidualRNN
from .utils import POS_ENC_BY_TYPES, PosEncoding2D
from .utils import SMTPosEncoding1D, SMTPosEncoding2D

RNNlike = Union[nn.RNN, nn.LSTM, nn.GRU]


CONV_LAYERS = {
  'Conv2d': nn.Conv2d,
  'TFConv2d': TFConv2d,
  'TFConv2dOpt': TFConv2dZeusOpt,
}


class ZeusEncoder(nn.Module):
  def __init__(
    self, 
    *,
    dim,
    enc_depth,
    cnn_ch:int, 
    cnn_stages, 
    cnn_blocks:int, 
    timestep_width=16,
    input_height=192, 
    dropout=0.2,
    conv_layer_name='TFConv2dOpt',
    **kwargs,
  ):
    super().__init__()
    
    self.cnn_stages = cnn_stages
    self.timestep_width = timestep_width
    self.timestep_width_reduced = self.timestep_width // (2 ** self.cnn_stages)
    assert self.timestep_width_reduced >= 1, f"Timestep width after conv stack is too small: Time step width {self.timestep_width} and CNN stages {self.cnn_stages}"
    
    ConvClass = CONV_LAYERS.get(conv_layer_name, nn.Conv2d)
    
    layers = []
    
    # Initial convolutional layer
    layers.append(
      nn.Conv2d(1, cnn_ch, kernel_size=3, stride=1, padding=1, bias=False)
    )
    
    in_channels = cnn_ch
    input_image_height = input_height
    
    # add residual blocks
    for i in range(cnn_stages):
      out_channels = min(dim, cnn_ch * (2 ** i))
      layers.append(
        ResNetLike(ConvClass, in_channels, out_channels, downsample=True, input_height=input_image_height)
      ) # only first layer do downsample
      input_image_height = math.ceil(input_image_height / 2)

      for _ in range(cnn_blocks - 1):
        layers.append(
          ResNetLike(ConvClass, out_channels, out_channels, downsample=False, input_height=input_image_height)
        )
      
      in_channels = out_channels
    
    self.conv = nn.Sequential(*layers)
    self.dropout = nn.Dropout(dropout)
    
    # calc rnn input size with last conv layer's out channels
    self.rnn_input_size = in_channels * (input_height // (2 ** cnn_stages))
    # initialize RNN layers
    layers = []
    # first RNN layer with input size above
    layers.append(
      nn.LSTM(
        input_size=self.rnn_input_size,
        hidden_size=dim,
        bidirectional=True,
        batch_first=True,
      )
    )
    
    # add more RNN layers if needed
    layers += [
      nn.LSTM(
        input_size=dim,
        hidden_size=dim,
        bidirectional=True,
        batch_first=True,
      )
      for _ in range(enc_depth - 1)
    ]
    
    self.rnn = ResidualRNN( 
      nn.ModuleList( layers ),
      dropout=dropout
    )
  
  
  def drop_redundant_columns(self, x):
    # drop last few columns if width is not multiple of timestep width
    _, w, _ = x.shape

    drop_len = w % self.timestep_width_reduced
    x = x[:, :-drop_len, :]

    # (N, W//timestep_width, H*C*timestep_width)
    x = x.reshape(
      x.shape[0], 
      x.shape[1] // self.timestep_width_reduced, 
      x.shape[2] * self.timestep_width_reduced,
    ) 
    
    return x


  def forward(self, x, *args, **kwargs):
    # x: gray-scale image (N, 1, H', W')
    x = self.conv(x) # (N, C, H, W)

    num_batch, *_, w = x.shape
    
    x = x.permute(0, 3, 2, 1)  # (N, W, H, C)
    x = x.reshape(num_batch, w, -1)  # (N, W, H*C)
    
    # drop last few columns if width is not multiple of timestep width
    if self.timestep_width_reduced > 1: 
      x = self.drop_redundant_columns(x) # (N, W, H*C)
    
    # before RNN dropout
    x = self.dropout(x)
    
    x, _ = self.rnn(x) # (N, W, dim)
    
    return (x, x), None 


class SMTEncoder(nn.Module):
  """
  due to SMT's architectural quirks,
  SMT's encoder is implemented as a part of the SMTDecoder
  This class just return the input as is, 
  and the actual encoding is done in the SMTDecoder
  """
  def __init__(
    self,
    *,
    dim,
    pos_enc_length=500,
    pos_enc_type='sinusoidal',
    pos_enc_nd=2,
    cnn_ch:list[int], 
    cnn_stages:int, 
    cnn_blocks:list[int], 
    input_height=256, 
    dropout=0.2,
    conv_layer_name='ConvNext',
    **kwargs,
    
  ):
    super().__init__()
    
    encoder_config = ConvNextConfig(
      num_channels=1,
      num_stages=cnn_stages, 
      hidden_sizes=list(cnn_ch), 
      depths=list(cnn_blocks),
    )
    
    self.encoder = ConvNextModel(encoder_config)
    self.pos_enc_2D = SMTPosEncoding2D(
      dim,
      pos_enc_length
    )
  
  
  def forward(self, x, *args, **kwargs):
    encoder_out = self.encoder(pixel_values=x).last_hidden_state
    encoder_out_2d = encoder_out + self.pos_enc_2D(encoder_out)
    
    encoder_out_2d_flat = torch.flatten(encoder_out_2d, start_dim=2, end_dim=3).permute(0, 2, 1)
    encoder_out_flat = torch.flatten(encoder_out, start_dim=2, end_dim=3).permute(0, 2, 1)
    
    return (encoder_out_2d_flat, encoder_out_flat), None


class ZeusLikeTransformerEncoder(ZeusEncoder):
  def __init__(
    self, 
    *,
    dim,
    enc_depth=2,
    num_heads=8,
    pos_enc_length=500,
    pos_enc_type='absemb',
    pos_enc_nd=1,
    cnn_ch, 
    cnn_stages, 
    cnn_resblocks, 
    timestep_width=16,
    input_height=192, 
    dropout=0.2,
    conv_layer_name='TFConv2dOpt',
    **kwargs,
  ):
    super().__init__(
      dim=dim, 
      enc_depth=enc_depth, 
      cnn_ch=cnn_ch, 
      cnn_stages=cnn_stages, 
      cnn_resblocks=cnn_resblocks,
      timestep_width=timestep_width,
      input_height=input_height,
      dropout=dropout,
      conv_layer_name=conv_layer_name,
      **kwargs,
    )

    # erase RNN layers from parent class
    self.rnn = None
    
    # projection layer for transformer
    self.input_proj = nn.Linear(self.rnn_input_size, dim) 

    assert pos_enc_type in POS_ENC_BY_TYPES, f'pos_enc_type should be in {list(POS_ENC_BY_TYPES.keys())}'
    EmbClass = POS_ENC_BY_TYPES[pos_enc_type]

    self.pos_enc_nd = pos_enc_nd
    assert self.pos_enc_nd in [1, 2], 'pos_enc_n_dim should be in [1, 2]'

    print(f'Using {self.pos_enc_nd}D {EmbClass} Positional Encoding')

    self.encoder_pos_emb = (
      EmbClass(dim, pos_enc_length)
      if self.pos_enc_nd == 1
      else
      PosEncoding2D(dim, pos_enc_length, EncClass=EmbClass)
    )
    
    self.transformer_encoder = Encoder(
      dim=dim,
      depth=enc_depth,
      heads=num_heads,
      attn_dropout=dropout,
      ff_dropout=dropout,
    )

  
  def get_mask_after_cnn(self, mask=None):
    # get after conv mask
    # mask: bool (N, input_width)  
    for _ in range(self.cnn_stages):
      mask = mask[:, ::2]
    
    return mask
    
  
  def forward(self, x, mask=None):
    # x: gray-scale image (N, 1, H', W')
    x = self.conv(x) # (N, C, H, W)

    num_batch, *_, w = x.shape
    
    x = x.permute(0, 3, 2, 1)  # (N, W, H, C)
    x = x.reshape(num_batch, w, -1)  # (N, W, H*C)
    
    # drop last few columns if width is not multiple of timestep width
    if self.timestep_width_reduced > 1: 
      x = self.drop_redundant_columns(x) # (N, W, H*C)
    
    # before transformer dropout
    x = self.dropout(x)
    
    # project to dim and add pos emb
    x = self.input_proj(x) # (N, W//timestep_width_reduced, dim)
    x += self.encoder_pos_emb(x)

    if isinstance(mask, torch.Tensor) and mask.numel() < 1:
      mask = None
    
    # if mask contains something
    if mask is not None: 
      mask = self.get_mask_after_cnn(mask)
    
    x = self.transformer_encoder(x, mask=mask) # (N, W, dim)
    
    return x, mask



# FOR PERCEPTUAL LOSS
class ZeusEyeball(nn.Module):
  def __init__(
    self, 
    dim,
    cnn_ch, 
    cnn_stages, 
    cnn_resblocks, 
    conv_layer_name='Conv2dOpt',
  ):
    super().__init__()
    
    self.cnn_stages = cnn_stages
    
    ConvClass = CONV_LAYERS.get(conv_layer_name, nn.Conv2d)
    
    layers = []
    
    # Initial convolutional layer
    layers.append(
      ConvClass(1, cnn_ch, kernel_size=3, stride=1, padding=1, bias=False)
    )
    
    in_channels = cnn_ch
    
    # add residual blocks
    for i in range(cnn_stages):
      out_channels = min(dim, cnn_ch * (2 ** i))
      layers.append(ResNetLike(ConvClass, in_channels, out_channels, downsample=True)) # only first layer do downsample
      
      for _ in range(cnn_resblocks - 1):
        layers.append(ResNetLike(ConvClass, out_channels, out_channels, downsample=False))
      
      in_channels = out_channels
    
    self.conv = nn.Sequential(*layers)


  def forward(self, x):
    return self.conv(x)