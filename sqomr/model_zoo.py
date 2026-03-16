from pathlib import Path
from typing import Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import nn as omr_nn


class OMRModel(nn.Module):
  def __init__(
    self,
    *,
    model_type,
    model_params,
    max_length,
    vocab,
    **kwargs
  ):
    super().__init__()
    
    self.max_length = max_length
    
    encoder_params = model_params.encoder_params
    decoder_params = model_params.decoder_params
    
    encoder_class = getattr(
      omr_nn.encoders, 
      encoder_params.name, 
      omr_nn.encoders.ZeusEncoder
    )
    self.encoder = encoder_class(
      dim=encoder_params.model_dim,
      enc_depth=encoder_params.num_layer,
      num_heads=encoder_params.num_head,
      pos_enc_length=encoder_params.pos_enc_length,
      pos_enc_type=encoder_params.pos_enc_type,
      pos_enc_nd=encoder_params.pos_enc_nd,
      cnn_ch=encoder_params.cnn_stack.cnn_ch,
      cnn_stages=encoder_params.cnn_stack.cnn_stages,
      cnn_blocks=encoder_params.cnn_stack.cnn_blocks,
      timestep_width=encoder_params.cnn_stack.timestep_width,
      input_height=encoder_params.cnn_stack.input_height,
      dropout=model_params.dropout_shared,
      conv_layer_name=encoder_params.cnn_stack.conv_layer_name,
      encoder_params=encoder_params,
      model_params=model_params,
      **kwargs,
    )

    decoder_class = getattr(
      omr_nn.decoders, 
      decoder_params.name, 
      omr_nn.decoders.ZeusDecoder
    )
    self.decoder = decoder_class(
      dim=decoder_params.model_dim,
      depth=decoder_params.num_layer,
      heads=decoder_params.num_head,
      dropout=model_params.dropout_shared,
      pos_enc_type=decoder_params.pos_enc_type,
      vocab=vocab,
      max_length=max_length,
      decoder_params=decoder_params,
      model_params=model_params,
      **kwargs,
    )


  def forward(
    self, 
    input_img:torch.Tensor, img_mask:torch.Tensor, 
    input_seq:torch.Tensor,
  ):
    context, context_mask = self.encoder(input_img, img_mask)
    out = self.decoder(context, input_seq, context_mask=context_mask)
    
    return out


  @torch.inference_mode()
  def inference(self, input_img:torch.Tensor, beam_size=1):
    context, _ = self.encoder(input_img)
    total_out = self.decoder.inference(context, beam_size=beam_size)
    
    return total_out