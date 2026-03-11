from pathlib import Path
from typing import List, Union

import torch
import torch.nn as nn

from x_transformers.x_transformers import AbsolutePositionalEmbedding


def apply_xavier_init(decoder):
  for name, param in decoder.named_parameters():
    if 'to_q' in name or 'to_k' in name or 'to_v' in name:
      torch.nn.init.xavier_uniform_(param, gain=0.5**0.5)
  
  return decoder



def apply_dropout_after_ff(decoder, dropout):
  for layer in decoder.layers:
    if 'FeedForward' in str(type(layer[1])):
      layer[1].ff.append(nn.Dropout(dropout))
  
  return decoder


def apply_dropout_after_attn(decoder, dropout):
  for layer in decoder.layers:
    if 'Attention' in str(type(layer[1])): 
      if isinstance(layer[1].to_out, nn.Sequential): # if GLU
        layer[1].to_out.append(nn.Dropout(dropout))
      elif isinstance(layer[1].to_out, nn.Linear): # if simple linear
        layer[1].to_out = nn.Sequential(layer[1].to_out, nn.Dropout(dropout))
      else:
        raise ValueError('to_out should be either nn.Sequential or nn.Linear')
  
  return decoder



class SinusoidalPosEncoding(nn.Module):
  """
  Sinusoidal Positional Encoding
  from "Attention is all you need" (2017) Vaswani et al.
  PE(pos, 2i)   = sin( pos / 10000^(2i/dim) )
  PE(pos, 2i+1) = cos( pos / 10000^(2i/dim) )

  where,
  pos: index in the sequence
  i: dimension index
  """
  def __init__(self, emb_dim, max_t):
    super().__init__()
    self.emb_dim = emb_dim
    self.max_t = max_t
    self.register_buffer('encoding', self._prepare_emb())
  
  
  def _prepare_emb(self):
    # dim_axis: 10000^(2*[0, dim//2]/dim) 
    # why [0, dim//2] not [0, dim]? 
    # Because sin, cos each take half of the dimensions
    dim_axis = 10000**(torch.arange(self.emb_dim//2) * 2 / self.emb_dim)
    timesteps = torch.arange(self.max_t)
    pos_enc_in = timesteps.unsqueeze(1) / dim_axis.unsqueeze(0) # (max_t, 1) / (1, dim//2) -> (max_t, dim//2)
    pos_enc_sin = torch.sin(pos_enc_in) # (max_t, dim//2)
    pos_enc_cos = torch.cos(pos_enc_in) # (max_t, dim//2)

    pos_enc = torch.stack([pos_enc_sin, pos_enc_cos], dim=-1) # (max_t, dim//2, 2)
    pos_enc = pos_enc.reshape([self.max_t, self.emb_dim]) # (max_t, dim) 
    
    return pos_enc
  
  
  def forward(self, x):
    # x: (N, T, dim)
    assert x.ndim in [2, 3], 'Input to SinusoidalPosEncoding should be 2D or 3D tensor'

    if x.ndim == 2:
      x = x.unsqueeze(0) # add batch dim
    
    x_t = x.shape[1]

    return self.encoding[:x_t, :]



POS_ENC_BY_TYPES = {
  'absemb': AbsolutePositionalEmbedding,
  'sinusoidal': SinusoidalPosEncoding,
}


class PosEncoding2D(nn.Module):
  def __init__(
    self, 
    emb_dim, 
    max_t:int|tuple[int]=500, 
    EncClass=AbsolutePositionalEmbedding,
  ):
    """
    emb_dim: embedding dimension (model dimension)
    max_t: length in each dimension (x, y)
    EncClass: class for positional embedding (AbsolutePositionalEmbedding or SinusoidalPosEncoding)
    """
    super().__init__()
    if isinstance(max_t, int):
      max_t = (max_t, max_t)
    
    self.emb_x = EncClass(emb_dim, max_t[0])
    self.emb_y = EncClass(emb_dim, max_t[1])
  
  
  def forward(self, t):
    pos_y = self.emb_y(t).reshape(1, t.shape[1], 1, t.shape[-1])
    pos_x = self.emb_x(t.transpose(1,2)).reshape(1, 1, t.shape[2], t.shape[-1]) 
    
    pos_emb = pos_y + pos_x
    
    return pos_emb



# Adapted and modified from SMT github repo
# Under MIT License
# https://github.com/antoniorv6/SMT/blob/master/smt_model/modeling_smt.py#L47
class SMTPosEncoding1D(nn.Module):
  """
  Sinusoidal Positional Encoding
  from "Attention is all you need" (2017) Vaswani et al.
  PE(pos, 2i)   = sin( pos / 10000^(2i/dim) )
  PE(pos, 2i+1) = cos( pos / 10000^(2i/dim) )

  where,
  pos: index in the sequence
  i: dimension index
  """
  def __init__(self, emb_dim, max_t):
    super().__init__()
    self.emb_dim = emb_dim
    self.max_t = max_t
    self.register_buffer(
      'encoding',
      self._prepare_emb(),
      persistent=False,
    )
  
  
  def _prepare_emb(self):
    encoding = torch.zeros(
      (self.max_t, self.emb_dim), 
      requires_grad=False
    )
    div = torch.arange(0., self.emb_dim, 2) # (dim//2,) | 2i for i in [0, dim//2)
    div = div / self.emb_dim # (dim//2,) | 2i/dim
    div = div * torch.log(torch.tensor(1e+4)) # (dim//2,) | (2i/dim) * log(10^4) = log(10000^(2i/dim))
    div = torch.exp(-div) # (dim//2,) | 1/10000^(2i/dim)
    
    l_pos = torch.arange(0., self.max_t).unsqueeze(1) # (max_t, 1)
    l_pos = l_pos * div # (max_t, dim//2)
    
    encoding[:, ::2] = torch.sin(l_pos) # even dimensions (2i) get sin
    encoding[:, 1::2] = torch.cos(l_pos) # odd dimensions (2i+1) get cos
    
    return encoding


  def forward(self, x):
    """
    Get 1D positional encoding according to the size of the input x
    x: Tensor(N, T, emb_dim)
    returns:
    - positional encoding of the same size as x
    - Tensor(N, T, emb_dim)
    """
    # (T, emb_dim) or (N, T, emb_dim)
    assert x.ndim in [2, 3], 'Input to SMTPosEncoding1D should be 2D or 3D tensor'
    
    if x.ndim == 2:
      x = x.unsqueeze(0) # (T, emb_dim) => (1, T, emb_dim)
    
    t = x.shape[1]
    
    return self.encoding[:t, :]



# Adapted and modified from SMT github repo
# Under MIT License
# https://github.com/antoniorv6/SMT/blob/master/smt_model/modeling_smt.py#L15
class SMTPosEncoding2D(nn.Module):
  def __init__(
    self, 
    emb_dim, 
    max_t:int|tuple[int]=500,  
  ):
    super().__init__()
    if isinstance(max_t, int):
      max_t = (max_t, max_t)
    
    self.emb_dim = emb_dim
    self.w_max = max_t[0]
    self.h_max = max_t[1]
    
    self.register_buffer(
      "encoding", 
      self._prepare_emb(),
      persistent=False,
    )
  
  
  def _prepare_emb(self):
    pos_enc = torch.zeros(
      (self.emb_dim, self.h_max, self.w_max), 
      requires_grad=False,
    )
    
    div = torch.exp(
      -torch.arange(0., self.emb_dim // 2, 2) / self.emb_dim * torch.log(torch.tensor(1e+4))
    ).unsqueeze(1)
    w_pos = torch.arange(0., self.w_max) * div
    h_pos = torch.arange(0., self.h_max) * div
    pos_enc[:self.emb_dim//2:2] = torch.sin(h_pos).unsqueeze(2).repeat(1, 1, self.w_max)
    pos_enc[1:self.emb_dim//2:2] = torch.cos(h_pos).unsqueeze(2).repeat(1, 1, self.w_max)
    pos_enc[self.emb_dim//2::2] = torch.sin(w_pos).unsqueeze(1).repeat(1, self.h_max, 1)
    pos_enc[self.emb_dim//2+1::2] = torch.cos(w_pos).unsqueeze(1).repeat(1, self.h_max, 1)
    
    return pos_enc
  
  
  def forward(self, x):
    """
    Get 2D positional encoding according to the size of the input x
    x: Tensor(N, emb_dim, H, W)
    returns:
    - positional encoding of the same size as x
    - Tensor(N, emb_dim, H, W)
    """
    assert x.ndim in [3, 4], 'Input to SMTPosEncoding2D should be 3D or 4D tensor'

    if x.ndim == 3:
      x = x.unsqueeze(0) # add batch dim
    
    x_h, x_w = x.shape[2], x.shape[3]

    return self.encoding[:, :x_h, :x_w]



class DimDropout(nn.Module):
  def __init__(self, p:float, dim_list):
    """
      p:  probability of an element to be zero-ed.
      dim_list: list of tuple of slice object eg. [(slice(None), slice(1, 2), slice(None))]
      eg. ex_tensor[(slice(None), slice(1, 2), slice(None))] == ex_tensor[:, 1:2, :]
    """
    super().__init__()
    self.p = torch.tensor(p)
    self.dim_list = dim_list
  
  
  def forward(self, x):
    clone = x.clone()
    
    if self.training:
      for dim in self.dim_list:
        mask = torch.bernoulli(torch.ones(clone[dim].shape[:2]) * (1-self.p))
        mask = mask.unsqueeze(-1)
        mask = mask.repeat(1, 1, clone.shape[-1])
        mask = mask.to(clone.device)
        
        clone[dim] *= mask
    
    return clone