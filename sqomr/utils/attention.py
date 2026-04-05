import math

import matplotlib.pyplot as plt

import numpy as np

import torch
import torch.nn.functional as F


class LayerPeeper:
  """
  A utility class to register/remove a forward hook function on a PyTorch module to capture
  default hook fn: intermediate outputs during the forward pass.
  
  """
  def __init__(self, target, use_only_last=False, hook_fn=None, extract_fn=None):
    self.use_only_last = use_only_last
    self.output = None if use_only_last else []
    
    if hook_fn:
      self.handler = target.register_forward_hook(hook_fn(self))
    else:
      self.handler = target.register_forward_hook(self.store_intermediates(extract_fn))
  
  
  @property
  def last(self):
    if self.use_only_last:
      return self.output
    else:
      return self.output[-1]
  
  
  def store_intermediates(self, extract_fn):
    def hook_fn(module, input, output):
      if extract_fn:
        output = extract_fn(output)
      
      if self.use_only_last:
        self.output = output.clone().detach()
      else:
        self.output.append(output.clone().detach())
    
    return hook_fn
  
  
  def remove(self):
    self.handler.remove()


def use_attn_weights(self):
  def hook_fn(module, _input, output):
    _q, _k, *_ = _input
    q = _q.clone().detach()
    k = _k.clone().detach()
    
    with module.sdp_context_manager():
    # with torch.backends.cuda.sdp_kernel(**module.sdp_kwargs):
      scale_factor = 1 / math.sqrt(q.size(-1))
      attn_weight = q @ k.transpose(-2, -1) * scale_factor
      attn_weight = torch.softmax(attn_weight, dim=-1)
    
    if self.use_only_last:
      self.output = attn_weight
    else:
      self.output.append(attn_weight)
  
  return hook_fn


def draw_attention_map(attn_weights: torch.Tensor):
  # attn_weights.shape: (n_timestep, num_heads, q_seq_len)
  n_heads = attn_weights.shape[1]
  
  fig = plt.figure(figsize=(8, 14), layout='tight', dpi=300.0)

  for i in range(n_heads):
    head = attn_weights[:, i, :].T.cpu()
    ax = fig.add_subplot(n_heads, 1, i+1)
    ax.matshow(head, interpolation='nearest')

  fig.canvas.draw()
  plt.close()

  return np.array(fig.canvas.renderer._renderer)