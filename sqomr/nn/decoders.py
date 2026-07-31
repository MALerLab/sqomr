import math
from typing import Union, Optional, Tuple

import numpy as np

import torch
from torch import nn
import torch.nn.functional as F

from transformers import ConvNextConfig, ConvNextModel
from x_transformers.x_transformers import LayerIntermediates

from .layers import (
  LSTMWithAttention, 
  TransformerDecoderLayers,
  SMTDecoderStack,
)
from .utils import POS_ENC_BY_TYPES, SMTPosEncoding1D, SMTPosEncoding2D

RNNlike = Union[nn.RNN, nn.LSTM, nn.GRU]


class ZeusDecoder(nn.Module):
  def __init__(
    self, 
    *,
    dim,
    vocab,
    max_length,
    **kwargs,
  ):
    super().__init__()
    
    self.vocab = vocab
    self.max_length = max_length + 1 # +1 for start/end tokens just in case.
    
    self.rnn_dim = dim
    self.embedding = nn.Embedding(vocab.size, self.rnn_dim)
    self.rnn = LSTMWithAttention(self.rnn_dim * 2, self.rnn_dim, self.rnn_dim, self.rnn_dim)
    self.fc = nn.Linear(self.rnn_dim, vocab.size)
  

  @property
  def device(self):
    return next(self.parameters()).device
  
  
  def forward(self, context, input_seq, debug=False, *args, **kwargs):
    batch_size = context.shape[0]
    max_len = input_seq.shape[1]
    
    embedded = self.embedding(input_seq)
    
    outputs = torch.zeros(batch_size, max_len, self.rnn_dim).to(self.device)
    
    # decoder initial states
    states = (
      torch.zeros(batch_size, self.rnn_dim).to(self.device), # hidden
      torch.zeros(batch_size, self.rnn_dim).to(self.device), # cell
    )
    
    self.rnn.attention.precompute(context)
    try:
      for t in range(max_len):
        x = embedded[:, t, :]
        
        hidden, cell = self.rnn(context, x, states)
        
        outputs[:, t, :] = hidden 
        
        states = (hidden, cell)
    finally:
      self.rnn.attention.clear_cache() 
    
    outputs = self.fc(outputs)
    
    return outputs
  
  
  @torch.inference_mode()
  def inference(self, context:torch.Tensor, beam_size=1):
    if beam_size > 1:
      return self._beam_search_inference(context, beam_size)
    
    return self._greedy_inference(context)
  
  
  def _greedy_inference(self, context:torch.Tensor):
    batch_size = context.shape[0]
    
    outputs = torch.zeros(batch_size, self.max_length).to(
      device=self.device,
      dtype=torch.long
    )
    is_ended = torch.zeros(batch_size).to(self.device, dtype=torch.bool)
    
    # decoder initial states
    states = (
      torch.zeros(batch_size, self.rnn_dim).to(self.device), # hidden
      torch.zeros(batch_size, self.rnn_dim).to(self.device), # cell
    )
    x = torch.ones(batch_size, 1) * self.vocab.sos_idx # (N, 1)
    x = x.to(self.device, dtype=torch.long)
    
    self.rnn.attention.precompute(context)
    try:
      for t in range(self.max_length):
        x = self.embedding(x) # (N, 1, D)
        x = x.squeeze(1) # (N, D)
        
        hidden, cell = self.rnn(context, x, states)
        
        logits = self.fc(hidden) # (N, vocab_size)
        last = logits.argmax(dim=-1) # (N,)
        
        outputs[:, t] = last
        
        x = last
        states = (hidden, cell)
        
        # check ended sequences
        is_ended += (last == self.vocab.eos_idx)
        if is_ended.all():
          break
    finally:
      self.rnn.attention.clear_cache()
    
    return outputs
  
  
  def _beam_search_inference(self, context:torch.Tensor, beam_size=5, length_penalty=0.6):
    batch_size = context.shape[0]
    assert batch_size == 1, "Batch size must be 1 for beam search."
    
    # Initialize beams
    # Each beam: (sequence, log_prob, (hidden_state, cell_state))
    states = (
      torch.zeros(batch_size, self.rnn_dim).to(self.device), # hidden
      torch.zeros(batch_size, self.rnn_dim).to(self.device), # cell
    )
    x = torch.ones(batch_size, 1) * self.vocab.sos_idx # (N, 1)
    x = x.to(self.device, dtype=torch.long)
    
    x = self.embedding(x)  # (1, 1, D)
    x = x.squeeze(1)  # (1, D)
    
    self.rnn.attention.precompute(context)
    
    hidden, cell = self.rnn(context, x, states)
    logits = self.fc(hidden)  # (1, vocab_size)
    log_probs = F.log_softmax(logits, dim=-1)
    
    beam_size = min(beam_size, self.vocab.size)
    top_log_probs, top_indices = torch.topk(log_probs[0], beam_size)
    
    beams = []
    for i in range(len(top_indices)):
      token = top_indices[i].item()
      token_log_prob = top_log_probs[i].item()
      sequence = [self.vocab.sos_idx, token]
      beams.append((sequence, token_log_prob, (hidden, cell)))
    
    completed_sequences = []
    
    for step in range(self.max_length - 1):  # -1 because we already generated first token
      if not beams:
        break
        
      candidates = []
      
      for sequence, current_log_prob, states in beams:
        if sequence[-1] == self.vocab.eos_idx:
          length_norm = ((5 + len(sequence)) / 6) ** length_penalty
          normalized_score = current_log_prob / length_norm
          completed_sequences.append((sequence, normalized_score))
          continue
          
        # Generate next token probabilities
        current_token = torch.tensor([[sequence[-1]]], device=self.device)
        x = self.embedding(current_token).squeeze(1)  # (1, D)
        
        hidden, cell = self.rnn(context, x, states)
        logits = self.fc(hidden)  # (1, vocab_size)
        log_probs = F.log_softmax(logits, dim=-1)  # (1, vocab_size)
        
        topk_log_probs, topk_indices = torch.topk(log_probs[0], beam_size)  # (1, beam_width)
        
        for i in range(len(topk_indices)):
          token_log_prob = topk_log_probs[i].item()
          token_idx = topk_indices[i].item()
          new_sequence = sequence + [token_idx]
          new_log_prob = current_log_prob + token_log_prob
          candidates.append((new_sequence, new_log_prob, (hidden, cell)))
      
      # Early stopping check
      candidates = sorted(candidates, key=lambda x: x[1], reverse=True)
      if len(completed_sequences) >= beam_size:
        # Sort completed sequences to find the worst score we're keeping
        completed_sequences = sorted(completed_sequences, key=lambda x: x[1], reverse=True)
        worst_completed_score = completed_sequences[beam_size - 1][1]
        
        # Check if best remaining beam can potentially beat worst completed sequence
        if beams and beams[0][1] < worst_completed_score:
          # Even the best remaining beam is worse than our worst completed sequence
          # No point continuing
          break
      
      beams = candidates[:beam_size]
      
    for sequence, log_prob, _ in beams:
      length_norm = ((5 + len(sequence)) / 6) ** length_penalty
      normalized_score = log_prob / length_norm
      completed_sequences.append((sequence, normalized_score))
    
    # Sort by score and return top beam_width results
    completed_sequences.sort(key=lambda x: x[1], reverse=True)
    
    self.rnn.attention.clear_cache()
    
    return completed_sequences[:beam_size]


class TransformerDecoder(nn.Module):
  def __init__(
    self, 
    *, 
    dim,  
    depth, 
    heads, 
    dropout,
    vocab, 
    max_length,
    pos_enc_type='absemb',
    cross_attend=True,
    **kwargs,
  ):
    super().__init__()
    self.vocab = vocab
    self.max_length = max_length + 1  # +1 for start/end tokens
    
    self.input_embedder = nn.Embedding(vocab.size, dim)
    self.emb_dropout = nn.Dropout(dropout)
    self.pos_enc = POS_ENC_BY_TYPES.get(pos_enc_type)(dim, self.max_length)
    
    self.decoder = TransformerDecoderLayers(
      dim=dim,
      depth=depth,
      heads=heads,
      dropout=dropout,
      cross_attend=cross_attend,
      **kwargs,
    )
    self.decoder_norm = nn.LayerNorm(dim)
    
    self.proj = nn.Linear(dim, vocab.size)


  @property
  def device(self):
    return next(self.parameters()).device
  

  def _get_embeddings(self, input_seq):
    emb = self.input_embedder(input_seq) 
    emb += self.pos_enc(emb)
    emb = self.emb_dropout(emb)

    return emb


  def forward(
    self, 
    context:torch.Tensor,
    input_seq:torch.Tensor,
    context_mask:torch.Tensor=None,
  ):
    emb = self._get_embeddings(input_seq)
    
    hidden = self.decoder(context, emb, context_mask=context_mask)
    hidden = self.decoder_norm(hidden)
    
    logits = self.proj(hidden)
    
    return logits
  

  def _prepare_inference(self, batch_size):
    total_out = []

    sos_idx = self.vocab.sos_idx

    if batch_size > 1:
      total_out += [[sos_idx]] * batch_size
    else:
      total_out.append(sos_idx)
    
    total_out = torch.tensor(total_out).to(self.device, dtype=torch.long)

    if batch_size < 2:
      total_out = total_out.unsqueeze(0)
    
    return total_out
  
  
  def _run_one_step(self, context, input_seq, cache=None):
    emb = self._get_embeddings(input_seq)

    hidden, cache = self.decoder(context, emb, cache=cache) # N x T x dim
    hidden = self.decoder_norm(hidden)

    logits = self.proj(hidden)
    
    return logits, cache
  

  def _update_total_out(self, total_out, logits):
    last = logits.argmax(dim=-1)
    last = last[:, -1:]
    total_out = torch.cat([total_out, last], dim=-1)
    
    return total_out, last
  
  
  @torch.inference_mode()
  def inference(self, context:torch.Tensor, *args, **kwargs): # beam_size is ignored here
    total_out = self._prepare_inference(context.shape[0])
    cache = LayerIntermediates()

    is_ended = torch.zeros(total_out.shape[0]).to(self.device, dtype=torch.bool)

    while total_out.shape[1] < self.max_length:
      logits, cache = self._run_one_step(context, total_out, cache=cache)
      total_out, last = self._update_total_out(total_out, logits)

      # check ended sequences
      is_ended += (last == self.vocab.eos_idx).squeeze(-1)
      if is_ended.all():
        break
    
    return total_out



class SMTDecoder(TransformerDecoder):
  def __init__(
    self,
    *, 
    dim,  
    depth, 
    heads, 
    dropout,
    vocab, 
    max_length,
    pos_enc_type='absemb',
    cross_attend=True,
    **kwargs,
  ):
    super().__init__(
      dim=dim,
      depth=depth,
      heads=heads,
      dropout=dropout,
      vocab=vocab,
      max_length=max_length,
      pos_enc_type=pos_enc_type,
      cross_attend=cross_attend,
      **kwargs,
    )
    
    model_params = kwargs.get('model_params')
    
    assert model_params is not None, "model_params must be provided for SMTDecoder"
    
    self.model_params = model_params
    
    encoder_params = model_params.encoder_params
    encoder_config = ConvNextConfig(
      num_channels=1,
      num_stages=encoder_params.cnn_stack.cnn_stages, 
      hidden_sizes=list(encoder_params.cnn_stack.cnn_ch), 
      depths=list(encoder_params.cnn_stack.cnn_blocks),
    )
    self.encoder = ConvNextModel(encoder_config)
    self.pos_enc_2D = SMTPosEncoding2D(
      dim,
      encoder_params.pos_enc_length
    )
    
    self.pos_enc = SMTPosEncoding1D(
      dim,
      self.max_length
    )
    self.decoder = SMTDecoderStack(
      num_dec_layers=depth,
      d_model=dim, 
      dim_ff=dim, 
      num_heads=heads,
    )
    
    self.decoder_dropout = nn.Dropout(dropout)
  
  
  def _generate_causal_mask(self, token_len, device):
    causal_mask = torch.triu(
        torch.ones(token_len, token_len, dtype=torch.bool, device=device),
        diagonal=1
      )
    return causal_mask
  
  
  def forward(
    self,
    encoder_input:torch.Tensor,
    decoder_input:torch.Tensor, 
    *args, **kwargs
  ):
    encoder_out = self.encoder(pixel_values=encoder_input).last_hidden_state
    encoder_out_2d = encoder_out + self.pos_enc_2D(encoder_out)
    
    encoder_out_2d_flat = torch.flatten(encoder_out_2d, start_dim=2, end_dim=3).permute(0, 2, 1)
    encoder_out_flat = torch.flatten(encoder_out, start_dim=2, end_dim=3).permute(0, 2, 1)
    
    emb = self._get_embeddings(decoder_input)
    
    causal_mask = self._generate_causal_mask(
      decoder_input.size(1), 
      self.device
    )
    
    decoder_out, _ = self.decoder(
      x=emb, 
      encoder_output_2D=encoder_out_2d_flat, 
      encoder_output_raw=encoder_out_flat, 
      attn_mask=causal_mask, 
      return_weights=False
    )
    
    decoder_out = self.decoder_dropout(decoder_out)
    
    logits = self.proj(decoder_out)
    
    return logits
  
  
  def _run_one_step(
    self, 
    encoder_output_2D, 
    encoder_output_raw, 
    input_seq, 
    *args,
  ):
    emb = self._get_embeddings(input_seq)
    
    causal_mask = self._generate_causal_mask(
      input_seq.size(1),
      self.device
    )
    
    decoder_out, _ = self.decoder(
      x=emb, 
      encoder_output_2D=encoder_output_2D, 
      encoder_output_raw=encoder_output_raw, 
      attn_mask=causal_mask, 
      return_weights=False
    )
    
    logits = self.proj(decoder_out)
    
    return logits, None
  
  
  @torch.inference_mode()
  def inference(self, encoder_input:torch.Tensor, *args, **kwargs):
    N, *_ = encoder_input.shape
    total_out = self._prepare_inference(N)
    
    encoder_out = self.encoder(pixel_values=encoder_input).last_hidden_state
    encoder_out_2d = encoder_out + self.pos_enc_2D(encoder_out)
    
    encoder_out_2d_flat = torch.flatten(encoder_out_2d, start_dim=2, end_dim=3).permute(0, 2, 1)
    encoder_out_flat = torch.flatten(encoder_out, start_dim=2, end_dim=3).permute(0, 2, 1)

    is_ended = torch.zeros(N).to(self.device, dtype=torch.bool)

    while total_out.shape[1] < self.max_length:
      logits, _ = self._run_one_step(
        encoder_output_2D=encoder_out_2d_flat,
        encoder_output_raw=encoder_out_flat,
        input_seq=total_out
      )
      total_out, last = self._update_total_out(total_out, logits)

      # check ended sequences
      is_ended += (last == self.vocab.eos_idx).squeeze(-1)
      if is_ended.all():
        break
    
    return total_out
