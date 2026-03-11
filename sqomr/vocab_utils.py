from typing import Union
from pathlib import Path
import re

import torch


class Vocab1d():
  def __init__(
    self, 
    *,
    entire_strs:str=None, 
    vocab_txt_fn:Union[Path,str]=None, 
    num_special_tokens:int=3,
    **kwargs,
  ) -> None:
    """
    if entire_strs is not None, it will be used to generate vocab.
    if vocab_txt_fn is not None, it will be used to load vocab.
    num_special_tokens:
      if 1: pad == sos == eos
      if 2: pad != sos == eos
      if 3: pad != sos != eos (default)
    """
    assert num_special_tokens in [1, 2, 3], 'num_special_tokens should be 1, 2 or 3.'
    self.num_special_tokens = num_special_tokens
    
    self.entire_strs = entire_strs
    self.vocab_txt_fn = vocab_txt_fn
    
    if self.vocab_txt_fn:
      self._load_vocab_txt() # load vocab from file to self.entire_strs
    
    self.vocab = self.get_vocab()
    self.tok2idx = { tok: idx for idx, tok in enumerate(self.vocab) }
    self.size = len(self.vocab)
  
  
  def _get_special_tokens(self) -> list[str]:
    raise NotImplementedError
  
  
  def _load_vocab_txt(self, vocab_txt_fn:Union[Path,str]) -> list[str]:
    raise NotImplementedError
  
  
  def get_vocab(self) -> list[str]:
    vocab = (
      self.entire_strs
      .replace('\n', ' ')
      .split(' ')
    )
    
    assert len(vocab) == len(set(vocab)), 'There are duplicated tokens in vocab file.'
    
    *_, special_tokens = self._get_special_tokens()
    
    num_special_tokens_from_txt = len( set(vocab[:3]).intersection(set(special_tokens)) )
    
    if num_special_tokens_from_txt < 1:
      print('WARNING: There is no special token in vocab file, could be a major issue.')
      vocab = special_tokens + vocab
    
    elif self.num_special_tokens != num_special_tokens_from_txt:
      raise(ValueError, 'Number of special tokens in vocab file is not matched with propvided num_special_tokens.')
    
    return vocab
  

  def encode(self, str:str) -> list[int]:
    raise NotImplementedError
  
  
  # encode input string to list of token indices
  def __call__(self, *args, **kwargs):
    return self.encode(*args, **kwargs)
  

  def __len__(self):
    return self.size
  
  
  @property
  def special_indices(self) -> list[int]:
    return [ self.pad_idx, self.sos_idx, self.eos_idx ]
  
  
  def _pre_decode(self, indices:Union[torch.Tensor, list[int]]) -> list[int]:
    if isinstance(indices, torch.Tensor):
      if indices.ndim == 2: # [1, seq_len]
        indices = indices.squeeze(0) # [seq_len]
      
      indices = indices.tolist()
    
    # drop <sos> token
    if indices[0] == self.sos_idx:
      indices = indices[1:]
    
    # slice indices before first eos token
    if self.eos_idx in indices:
      indices = indices[:indices.index(self.eos_idx)]
    
    return indices
  
  
  def decode(self, indices:Union[torch.Tensor, list[int]]) -> str:
    raise NotImplementedError



class LMXVocab(Vocab1d):
  def __init__(
    self, 
    *,
    entire_strs:str=None, 
    vocab_txt_fn:Union[Path,str]=None, 
    num_special_tokens:int=3,
    **kwargs,
  ) -> None:
    """
    if entire_strs is not None, it will be used to generate vocab.
    if vocab_txt_fn is not None, it will be used to load vocab.
    num_special_tokens:
      if 1: pad == sos == eos
      if 2: pad != sos == eos
      if 3: pad != sos != eos (default)
    """
    super().__init__(
      entire_strs=entire_strs, 
      vocab_txt_fn=vocab_txt_fn, 
      num_special_tokens=num_special_tokens,
    )

    self.pad_token, self.sos_token, self.eos_token, _ = self._get_special_tokens()
    
    self.pad_idx, self.sos_idx, self.eos_idx = [ 
      self.tok2idx[t] 
      for t in [self.pad_token, self.sos_token, self.eos_token] 
    ]
  
  
  def _get_special_tokens(self) -> list[str]:
    match self.num_special_tokens:
      case 1:
        special_tokens = ['<pad>']
        pad_token = sos_token = eos_token = '<pad>'
      case 2:
        special_tokens = ['<pad>', '<start>']
        pad_token = '<pad>'
        sos_token = eos_token = '<start>'
      case 3:
        special_tokens = ['<pad>', '<start>', '<end>']
        pad_token = '<pad>'
        sos_token = '<start>'
        eos_token = '<end>'
    
    return pad_token, sos_token, eos_token, special_tokens
  
  
  def _load_vocab_txt(self) -> list[str]:
    if isinstance(self.vocab_txt_fn, str):
      self.vocab_txt_fn = Path(self.vocab_txt_fn)
    
    assert self.vocab_txt_fn.exists(), f'vocab file not found: {self.vocab_txt_fn}' 
    
    with open(self.vocab_txt_fn, 'r') as f:
      vocab = [ l.strip() for l in f.readlines() if l.strip() ]
    
    self.entire_strs = '\n'.join(vocab)
    
    return self.entire_strs
  

  def encode(self, lmx_str:str) -> list[int]:
    words = (
      lmx_str
      .replace('\n', '')
      .split(' ')
    )

    words = [self.sos_token] + words + [self.eos_token]

    encoded = []

    for w in words:
      encoded.append(self.tok2idx[w])
    
    return encoded
  
  
  def decode(self, indices:Union[torch.Tensor, list[int]]) -> str:
    indices = self._pre_decode(indices)
    
    special_indices = set(self.special_indices)
    
    indices_decoded = [
      self.vocab[idx] for idx in indices 
      if idx not in special_indices # pad, sos, eos
    ]
    
    lmx_decoded = ' '.join(indices_decoded)
    
    return lmx_decoded



class KERNVocab(LMXVocab):
  def __init__(
    self,
    *,
    entire_strs:str=None, 
    vocab_txt_fn:Union[Path,str]=None, 
    num_special_tokens:int=3,
    variant:str='krn',
    **kwargs,
  ):
    """
    if entire_strs is not None, it will be used to generate vocab.
    if vocab_txt_fn is not None, it will be used to load vocab.
    num_special_tokens:
      if 1: pad == sos == eos
      if 2: pad != sos == eos
      if 3: pad != sos != eos (default)
    variant:
      'krn': default KERN
      'bekrn': BEKERN
      'ekrn': EKERN
    """
    super().__init__(
      entire_strs=entire_strs, 
      vocab_txt_fn=vocab_txt_fn, 
      num_special_tokens=num_special_tokens,
    )
    
    self.kern_type = variant
  
  
  @staticmethod
  def parse_kern(kern_str:str, kern_type:str, remove_stem_directions:bool=False) -> list[str]:
    # filter comment lines
    kern_str = kern_str.replace('**ekern', '**kern')
    lines = kern_str.split('\n')
    lines = [
      l
      for l in lines
      if l[0:1] != '!'
    ]
    
    # filter out blank line
    lines = [
      l.strip()
      for l in lines
      if l.strip()
    ]
    
    kern_str = '\n'.join(lines)
    
    # remove measure numbers
    # which are numeric values after '='
    kern_str = re.sub("(?<=\=)\d+", "", kern_str)

    # replace whitespaces with tokens
    kern_str = kern_str.replace(' ', ' <s> ')
    kern_str = kern_str.replace('\t', ' <t> ')
    kern_str = kern_str.replace('\n', ' <b> ')
    
    # remove stem direction indicators
    if remove_stem_directions:
      kern_str = kern_str.replace(' /', '')
      kern_str = kern_str.replace(' \\', '')
      kern_str = kern_str.replace('·/', '')
      kern_str = kern_str.replace('·\\', '')

    if kern_type == 'krn':
      kern_str = kern_str.replace('·', '').replace('@', '') # remove all separators
    elif kern_type == 'ekrn':
      kern_str = kern_str.replace('·', ' ').replace('@', '') # use only dot separators
    elif kern_type == 'bekrn':
      kern_str = kern_str.replace('·', ' ').replace('@', ' ') # use both dot and at separators

    return kern_str.strip().split(" ")


  def encode(self, kern_str:str) -> list[int]:
    """
    kern_str: kern formatted file as a single string
    """
    words = self.parse_kern(kern_str, self.kern_type)
    words = [self.sos_token] + words + [self.eos_token]

    encoded = []

    for w in words:
      encoded.append(self.tok2idx[w])
    
    return encoded
  
  
  def decode(self, indices:Union[torch.Tensor, list[int]]) -> str:
    indices = self._pre_decode(indices)
    
    special_indices = set(self.special_indices)
    
    tokens = [
      self.vocab[idx] for idx in indices 
      if idx not in special_indices # pad, sos, eos
    ]
    
    decoded = "".join(tokens)
    decoded = decoded.replace('<s>', ' ')
    decoded = decoded.replace('<t>', '\t')
    decoded = decoded.replace('<b>', '\n')
    
    return decoded