from typing import Tuple, Union
import math

import torch
from torch import nn
import torch.nn.functional as F

from x_transformers import Decoder
from x_transformers.x_transformers import LayerIntermediates, exists
from .utils import (
  apply_xavier_init as apply_xavier_init_fn,
  apply_dropout_after_ff as apply_dropout_after_ff_fn,
  apply_dropout_after_attn as apply_dropout_after_attn_fn,
)



class TFConv2d(torch.nn.Conv2d):
  def __init__(
    self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True,
    input_height=None
  ):
    super().__init__(in_channels, out_channels, kernel_size, stride=stride, padding=0, dilation=dilation, groups=groups, bias=bias)


  def _calc_same_pad(self, i: int, k: int, s: int, d: int) -> int:
    """
    i: input size (height or width)
    k: kernel size
    s: stride
    d: dilation
    """
    o = math.ceil(i / s) # output size
    return max((o - 1) * s + (k - 1) * d + 1 - i, 0)
  
  
  def forward(self, x: torch.Tensor) -> torch.Tensor:
    h, w = x.shape[-2:]

    pad_h = self._calc_same_pad(
      i=h, 
      k=self.kernel_size[0], 
      s=self.stride[0], 
      d=self.dilation[0]
    )
    pad_w = self._calc_same_pad(
      i=w, 
      k=self.kernel_size[1], 
      s=self.stride[1], 
      d=self.dilation[1]
    )

    if pad_h > 0 or pad_w > 0:
      x = F.pad(
        x, 
        [
          pad_w // 2, # left
          pad_w - pad_w // 2, # right
          pad_h // 2, # top
          pad_h - pad_h // 2 # bottom
        ]
      )
    
    return super().forward(x)



class TFConv2dZeusOpt(torch.nn.Conv2d):
  """
  Optimized TF.Conv2d with padding='same' for zeus resnet-like blocks.
  kernel_size should be 3
  stride should be 2
  dilation should be 1
  input_height should be fixed

  with fixed setting, the set of padding values is reduced to two:
  even: (0, 1)
  odd: (1, 1)
  """
  def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, input_height=None):
    super().__init__(in_channels, out_channels, kernel_size=3, stride=stride, bias=bias)

    self.input_height = input_height
    self.pad_end = 1

    # Pre-compute height padding if height is fixed
    self.pad_top = 1 if input_height&1 else 0

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    _, w = x.shape[-2:]
    
    pad_start = 1 if w&1 else 0
    
    # Apply padding only if needed
    x = F.pad(x, [pad_start, self.pad_end, self.pad_top, self.pad_end])
    
    return super().forward(x)



# ResNet blocks
class ResNetLike(nn.Module):
  def __init__(self, ConvClass, in_channels, out_channels, downsample=False, input_height=None):
    super().__init__()
    self.input_height = input_height

    self.residual_layer = nn.Identity()
    self.downsample = downsample
    
    if self.downsample:
      self.residual_layer = nn.Sequential(
        ConvClass(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False, input_height=self.input_height),
        nn.BatchNorm2d(out_channels) 
      )
    
    conv_layers = []
    
    if self.downsample:
      conv_layers.append(
        ConvClass(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False, input_height=self.input_height)
      )
    else:
      conv_layers.append(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
      )
    
    conv_layers.extend([
      nn.BatchNorm2d(out_channels),
      nn.ReLU(inplace=True),
      nn.Conv2d(
        out_channels, 
        out_channels, 
        kernel_size=3, 
        stride=1, 
        padding=1, 
        bias=False,
      ),
      nn.BatchNorm2d(out_channels)
    ])
    
    self.conv_stack = nn.Sequential( *conv_layers )
    
    self.relu = nn.ReLU(inplace=True)
  
  
  def forward(self, x):
    residual = self.residual_layer(x)
    hidden = self.conv_stack(x)
    
    hidden = hidden + residual
    hidden = self.relu(hidden)
    
    return hidden



# Residual RNN
class ResidualRNN(nn.Module):
  def __init__(self, layers:nn.ModuleList, dropout:float=0.2):
    # layers: ModuleList of RNNLike layers
    
    super().__init__()
    
    self.layers = layers
    self.num_layers = len(layers)
    
    # can reuse single dropout instance however, it is not recommended
    self.dropout = nn.ModuleList([ nn.Dropout(dropout) for _ in range(self.num_layers) ])
  
  
  def forward(self, x):
    for i in range(self.num_layers):
      residual = x
      x, states = self.layers[i](x) # x: (N, L, Dir*dim)
      
      # sum directions
      x = x.reshape(x.shape[0], x.shape[1], 2, -1) # (N, L, Dir, dim)
      x = x.transpose(-1, -2) # (N, L, dim, Dir)
      x = x.sum(dim=-1) # (N, L, dim)
      
      x = self.dropout[i](x)
      
      # residual connection
      if i > 0: # skip first layer since input is not from RNN
        x = x + residual
    
    return x, states



# Attention mechanism
class BahdanauAttention(nn.Module):
  def __init__(self, encoder_dim, decoder_dim, attention_dim):
    super().__init__()
    
    self.encoder_proj = nn.Linear(encoder_dim, attention_dim)
    self.decoder_proj = nn.Linear(decoder_dim*2, attention_dim) # fixed to hidden:cell
    self.score = nn.Linear(attention_dim, 1)
  
  
  def forward(self, encoder_outputs, decoder_hidden):
    # encoder_outputs: (N, T, dim)
    # decoder_hidden: (N, dim)
    encoder_proj = self.encoder_proj(encoder_outputs) # (N, T, attention_dim)
    decoder_proj = self.decoder_proj(decoder_hidden).unsqueeze(1) # (N, 1, attention_dim)
    
    # (N, T, attention_dim) -> (N, T, 1) -> (N, T)
    scores = self.score(torch.tanh(encoder_proj + decoder_proj)).squeeze(-1)
    attn_weights = F.softmax(scores, dim=-1)
    attn_weights = attn_weights.unsqueeze(1) # (N, 1, T)
    
    context = torch.bmm(attn_weights, encoder_outputs).squeeze(1)
    
    return context, attn_weights



class LSTMWithAttention(nn.Module):
  def __init__(self, input_dim, hidden_dim, encoder_dim, attention_dim):
    super().__init__()
    
    self.attention = BahdanauAttention(encoder_dim=encoder_dim, decoder_dim=hidden_dim, attention_dim=attention_dim)
    self.rnn = nn.LSTMCell(input_dim, hidden_dim)
  
  
  def forward(self, encoder_outputs, x, states:tuple[torch.Tensor,torch.Tensor]):
    # Consider only single step
    # encoder_outputs: (N, T, D)
    # x: (N, D)
    # states: tuple[ (N, D), (N, D) ]
    
    prev_state = torch.cat(states, dim=-1) # (N, 2*D)
    
    context, _ = self.attention(encoder_outputs, prev_state)
    
    rnn_input = torch.cat([x, context], dim=-1)
    
    hidden, cell = self.rnn(rnn_input, states)
    
    return hidden, cell



# wrapper for x_transformers.Decoder with xavier init and dropout
class TransformerDecoderLayers(nn.Module):
  def __init__(
    self, 
    *,
    dim,
    depth,
    heads,
    dropout,
    cross_attend=True,
    apply_xavier_init=True,
    apply_dropout_after_ff=True,
    apply_dropout_after_attn=True,
    **kwargs,
  ):
    super().__init__()

    # custom layer order from config
    custom_layers = None
    decoder_params = kwargs['decoder_params']
    layer_order = decoder_params.get('layer_order')
    if layer_order:
      custom_layers = tuple(
        l
        for _ in range(depth)
        for l in layer_order
      )

    decoder = Decoder(
      dim=dim,
      depth=depth,
      heads=heads,
      attn_dropout=dropout,
      ff_dropout=dropout,
      attn_flash=True,
      cross_attend=cross_attend,
      custom_layers=custom_layers,
    )

    # Apply custom initializations and dropout if specified
    if apply_xavier_init:
      decoder = apply_xavier_init_fn(decoder)
    if apply_dropout_after_ff:
      decoder = apply_dropout_after_ff_fn(decoder, dropout)
    if apply_dropout_after_attn:
      decoder = apply_dropout_after_attn_fn(decoder, dropout)
    
    self.decoder = decoder

  def forward(
    self, 
    context, 
    input_seq, 
    mask=None, 
    context_mask=None, 
    cache=None
  ):
    # inference mode
    if cache is not None:
      if cache.hiddens is None: 
        cache = None
      
      hidden, cache = self.decoder(
        input_seq, 
        context=context, 
        context_mask=context_mask,
        cache=cache, return_hiddens=True
      )
      
      return hidden, cache
    
    # training mode
    return self.decoder(input_seq, context=context, context_mask=context_mask)