import warnings
import math
from functools import partial
from typing import Optional, Tuple, Union
from packaging import version

import torch
from torch import nn
import torch.nn.functional as F

from x_transformers import Decoder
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
    
    self._encoder_proj_cache = None
  
  
  def precompute(self, encoder_outputs):
    # Compute encoder_proj once before a decoding loop so it isn't rerun every step.
    # encoder_outputs: (N, T, dim) — the fixed context that doesn't change across steps.
    self._encoder_proj_cache = self.encoder_proj(encoder_outputs)
  
  
  def clear_cache(self):
    self._encoder_proj_cache = None
  
  
  def forward(self, encoder_outputs, decoder_hidden):
    # encoder_outputs: (N, T, dim)
    # decoder_hidden: (N, dim)
    
    # use cached encoder_proj if available, otherwise compute it on the fly
    if self._encoder_proj_cache is not None:
      encoder_proj = self._encoder_proj_cache # (N, T, attention_dim)
    else:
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


# Adapted and modified from SMT github repo
# Under MIT License
# https://github.com/antoniorv6/SMT/blob/master/smt_model/modeling_smt.py#L76
class SMTMultiHeadAttention(nn.Module):
  def __init__(
    self, 
    d_model:int, 
    num_heads:int, 
    dropout: float=0.1,
    bias:bool=True,
    sdp_kwargs: dict = dict(
      enable_flash = True,
      enable_math = True,
      enable_mem_efficient = True
    )
  ):
    super().__init__()
    
    assert(d_model % num_heads == 0), "The embeddings depth must be divisible by the number of heads"
    
    self.d_model = d_model
    self.num_heads = num_heads
    self.d_head = d_model // num_heads
    self.scale = self.d_head ** -0.5
    
    # Check for flash attention availability
    torch_version = version.parse(torch.__version__)
    assert not (torch_version < version.parse('2.3')), 'in order to use flash attention, you must be using pytorch 2.3 or above'
    assert hasattr(F, 'scaled_dot_product_attention'), "Your PyTorch version does not have scaled_dot_product_attention. Please upgrade to PyTorch 2.3 or above."
    
    from torch.nn.attention import SDPBackend

    str_to_backend = dict(
      enable_flash = SDPBackend.FLASH_ATTENTION,
      enable_mem_efficient = SDPBackend.EFFICIENT_ATTENTION,
      enable_math = SDPBackend.MATH,
      enable_cudnn = SDPBackend.CUDNN_ATTENTION,
    )

    sdpa_backends = [
      str_to_backend[enable_str] 
      for enable_str, enable in sdp_kwargs.items() 
      if enable
    ]
    
    self.sdp_context_manager = partial(torch.nn.attention.sdpa_kernel, sdpa_backends)
    self.has_flash_attn = True
    
    
    self.q_proj = nn.Linear(d_model, d_model, bias=bias)
    self.k_proj = nn.Linear(d_model, d_model, bias=bias)
    self.v_proj = nn.Linear(d_model, d_model, bias=bias)
    self.out_proj = nn.Linear(d_model, d_model, bias=bias)
    
    self._init_parameters()
    
    self.dropout = nn.Dropout(dropout)
      

  def _init_parameters(self):
    nn.init.xavier_uniform_(self.q_proj.weight)
    nn.init.xavier_uniform_(self.k_proj.weight)
    nn.init.xavier_uniform_(self.v_proj.weight)
  

  def _split_heads(self, tensor:torch.Tensor) -> torch.Tensor:
    """Split the heads and put them into a batch-first format."""
    batch_size, seq_len, _ = tensor.shape
    tensor = tensor.view(batch_size, seq_len, self.num_heads, self.d_head)
    tensor = tensor.transpose(1, 2) # (batch_size, num_heads, seq_len, d_head)
    
    return tensor
  

  def _merge_heads(self, tensor: torch.Tensor) -> torch.Tensor:
    """Merge heads and transpose back to batch-first format."""
    batch_size = tensor.shape[0]
    tensor = tensor.transpose(1, 2) # (batch_size, seq_len, num_heads, d_head)
    tensor = tensor.reshape(batch_size, -1, self.d_model) # (batch_size, seq_len, d_model)
    tensor = tensor.contiguous()
    
    return tensor
      


  def compute_flash_attn(
    self, 
    q:torch.Tensor, 
    k:torch.Tensor, 
    v:torch.Tensor, 
    attn_mask:Optional[torch.Tensor]=None,
  ):
    with warnings.catch_warnings():
      warnings.simplefilter("ignore")
      if attn_mask is not None:
        attn_mask = ~attn_mask
      
      with self.sdp_context_manager():
        attn_output = F.scaled_dot_product_attention(
          q, k, v,
          attn_mask=attn_mask,
          dropout_p=self.dropout.p if self.training else 0.0,
          is_causal = False, 
          scale=self.scale
        )
        return attn_output
  
  
  def _compute_regular_attention(
    self, 
    q:torch.Tensor, 
    k:torch.Tensor, 
    v:torch.Tensor,
    key_padding_mask:Optional[torch.Tensor]=None, 
    attn_mask:Optional[torch.Tensor]=None,
  ):
    attn_weights = (q @ k.transpose(-2, -1))
    attn_weights = attn_weights * self.scale
      
    if attn_mask is not None:
      if attn_mask.dtype == torch.bool:
        attn_weights.masked_fill_(~attn_mask, float('-inf'))
      else:
        attn_weights += attn_mask
    
    if key_padding_mask is not None:
      attn_weights.masked_fill_(
        ~key_padding_mask.unsqueeze(1).unsqueeze(2),
        float('-inf')
      )
    
    attn_probs = F.softmax(attn_weights, dim=-1)
    attn_probs = self.dropout(attn_probs)
    attn_output = attn_probs @ v
    
    return attn_output, attn_weights
  
  
  def forward(
    self,
    query:torch.Tensor,
    key:Optional[torch.Tensor]=None, 
    value:Optional[torch.Tensor]=None,
    key_padding_mask:Optional[torch.Tensor]=None, 
    attn_mask:Optional[torch.Tensor]=None,
    need_weights:bool=False
  ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    
    if key is None and value is None: 
      q = self.q_proj(query)
      k = self.k_proj(query)
      v = self.v_proj(query)
    
    else:
      if key is None or value is None:
        raise ValueError("Both key and value must be provided for cross-attention")
    
      # We manually multiply each weight section from qkv_proj to their respective vectors
      q = self.q_proj(query)
      k = self.k_proj(key)
      v = self.v_proj(value)
    
    # Split the heads in q, k and v
    q = self._split_heads(q)
    k = self._split_heads(k)
    v = self._split_heads(v)
    
    use_flash_attn = self.has_flash_attn and not need_weights
    
    if use_flash_attn:
      attn_output = self.compute_flash_attn(q, k, v, attn_mask=attn_mask)
      attn_weights = None
    else:
      attn_output, attn_weights = self._compute_regular_attention(q, k, v, key_padding_mask, attn_mask)
    
    output = self._merge_heads(attn_output)
    output = self.out_proj(output)
    
    if need_weights:
      return output, attn_weights
    
    return output, None


# Adapted and modified from SMT github repo
# Under MIT License
# https://github.com/antoniorv6/SMT/blob/master/smt_model/modeling_smt.py#L200
class SMTDecoderLayer(nn.Module):
  def __init__(
    self, 
    d_model:int, 
    num_heads:int, 
    dim_ff:int,
    dropout:float = 0.1, 
    activation:str = "relu"
  ):
    super().__init__()
    self.self_attn = SMTMultiHeadAttention(
      d_model=d_model, 
      num_heads=num_heads, 
      dropout=dropout,
    )
    self.cross_attn = SMTMultiHeadAttention(
      d_model=d_model, 
      num_heads=num_heads, 
      dropout=dropout,
    )
    
    self.activation = nn.ReLU() if activation.lower() == "relu" else nn.GELU()
    
    self.ffn = nn.Sequential(
      nn.Linear(d_model, dim_ff),
      self.activation,
      nn.Dropout(dropout),
      nn.Linear(dim_ff, d_model)
    )
    
    self.norm_layers = nn.ModuleList([
      nn.LayerNorm(d_model) 
      for _ in range(3)
    ])
    self.dropout_layers = nn.ModuleList([
      nn.Dropout(dropout) for _ in range(3)
    ])
  
  
  def forward(
    self,
    x:torch.Tensor,
    encoder_output_key:torch.Tensor,
    encoder_output_value:torch.Tensor,
    attn_mask:Optional[torch.Tensor]=None,
    padding_mask:Optional[torch.Tensor]=None,
    memory_key_padding_mask:Optional[torch.Tensor]=None,
    return_weights=False,
  ):
    attn_output, self_weights = self.self_attn(
      query=x, 
      key=None, value=None, 
      key_padding_mask=padding_mask, 
      attn_mask=attn_mask
    )
    
    x = x + self.dropout_layers[0](attn_output)
    x = self.norm_layers[0](x)
    
    attn_output, cross_weights = self.cross_attn(
      query=x,
      key=encoder_output_key,
      value=encoder_output_value,
      key_padding_mask=memory_key_padding_mask
    )
    
    x = x + self.dropout_layers[1](attn_output)
    x = self.norm_layers[1](x)
    
    ffn_output = self.ffn(x)
    x = x + self.dropout_layers[2](ffn_output)
    x = self.norm_layers[2](x)
    
    if return_weights:
      return x, [self_weights, cross_weights]
      
    return x, None


# Adapted and modified from SMT github repo
# Under MIT License
# https://github.com/antoniorv6/SMT/blob/master/smt_model/modeling_smt.py#L258
class SMTDecoderStack(nn.Module):
  def __init__(
    self, 
    num_dec_layers:int,
    d_model:int, 
    dim_ff:int, 
    num_heads:int,
  ):
    super().__init__()
    self.layers = nn.ModuleList([
      SMTDecoderLayer(
        d_model=d_model, 
        num_heads=num_heads, 
        dim_ff=dim_ff
      ) 
      for _ in range(num_dec_layers)
    ])
    
    
  def forward(
    self,
    x:torch.Tensor, 
    encoder_output_2D:torch.Tensor, 
    encoder_output_raw:torch.Tensor,
    attn_mask:Optional[torch.Tensor]=None,
    padding_mask:Optional[torch.Tensor]=None,
    return_weights=False,
  ):
    
    output = x
    all_weights = {
      "self_attn": [],
      "cross_attn": []
    }
    
    for i, dec_layer in enumerate(self.layers):
      output, weights = dec_layer(
        x=output, 
        encoder_output_key=encoder_output_2D,
        encoder_output_value=encoder_output_raw, 
        attn_mask=attn_mask, 
        padding_mask=padding_mask,
        return_weights=return_weights
      )
      if return_weights:
        all_weights["self_attn"].append(weights[0])
        all_weights["cross_attn"].append(weights[1])
    
    if return_weights:
      return output, all_weights
    
    return output, None