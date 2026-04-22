from typing import Union
from pathlib import Path
import re

import torch

from tokenizers import Tokenizer, AddedToken

from modules.omrdp.omrdp.utils.symbolic.krn import parse_ekrn
from modules.omrdp.omrdp.utils.symbolic.abc import parse_eabc, eabc_to_abc



class Vocab1d():
  def __init__(
    self, 
    *,
    entire_strs:str=None, 
    vocab_fn:Union[Path,str]=None, 
    num_special_tokens:int=3,
    **kwargs,
  ) -> None:
    """
    if entire_strs is not None, it will be used to generate vocab.
    if vocab_fn is not None, it will be used to load vocab.
    num_special_tokens:
      if 1: pad == sos == eos
      if 2: pad != sos == eos
      if 3: pad != sos != eos (default)
    """
    assert num_special_tokens in [1, 2, 3], 'num_special_tokens should be 1, 2 or 3.'
    self.num_special_tokens = num_special_tokens
    
    self.entire_strs = entire_strs
    self.vocab_fn = vocab_fn
    
    if self.vocab_fn:
      self._load_vocab() # load vocab from file to self.entire_strs
    
    self.vocab = self.get_vocab()
    self.tok2idx = { tok: idx for idx, tok in enumerate(self.vocab) }
    self.size = len(self.vocab)
  
  
  def _get_special_tokens(self) -> list[str]:
    raise NotImplementedError
  
  
  def _load_vocab(self) -> list[str]:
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
    
    vocab += [ '<unk>' ]
    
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
    vocab_fn:Union[Path,str]=None, 
    num_special_tokens:int=3,
    **kwargs,
  ) -> None:
    """
    if entire_strs is not None, it will be used to generate vocab.
    if vocab_fn is not None, it will be used to load vocab.
    num_special_tokens:
      if 1: pad == sos == eos
      if 2: pad != sos == eos
      if 3: pad != sos != eos (default)
    """
    super().__init__(
      entire_strs=entire_strs, 
      vocab_fn=vocab_fn, 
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
  
  
  def _load_vocab(self) -> list[str]:
    if isinstance(self.vocab_fn, str):
      self.vocab_fn = Path(self.vocab_fn)
    
    assert self.vocab_fn.exists(), f'vocab file not found: {self.vocab_fn}' 
    
    with open(self.vocab_fn, 'r') as f:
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
      idx = self.tok2idx.get(w, self.tok2idx['<unk>'])
      encoded.append(idx)
    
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
    vocab_fn:Union[Path,str]=None, 
    num_special_tokens:int=3,
    variant:str='krn',
    **kwargs,
  ):
    """
    if entire_strs is not None, it will be used to generate vocab.
    if vocab_fn is not None, it will be used to load vocab.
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
      vocab_fn=vocab_fn, 
      num_special_tokens=num_special_tokens,
    )
    
    self.krn_type = variant
  
  
  def parse_krn(
    self,
    krn_str:str, 
    remove_stem_directions:bool=False
  ) -> list[str]:
    
    return parse_ekrn(
      krn_str=krn_str,
      krn_type=self.krn_type,
      remove_stem_directions=remove_stem_directions,
    )


  def encode(
    self, 
    krn_str:str,
    remove_stem_directions:bool=False
  ) -> list[int]:
    """
    krn_str: kern formatted file as a single string
    """
    words = self.parse_krn(krn_str, remove_stem_directions=remove_stem_directions)
    words = [self.sos_token] + words + [self.eos_token]

    encoded = []

    for w in words:
      idx = self.tok2idx.get(w, self.tok2idx['<unk>'])
      encoded.append(idx)
    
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


class EABCVocab(LMXVocab):
  def __init__(
    self,
    *,
    entire_strs:str=None, 
    vocab_fn:Union[Path,str]=None, 
    num_special_tokens:int=3,
    variant:str='eabc',
    **kwargs,
  ):
    """
    if entire_strs is not None, it will be used to generate vocab.
    if vocab_fn is not None, it will be used to load vocab.
    num_special_tokens:
      if 1: pad == sos == eos
      if 2: pad != sos == eos
      if 3: pad != sos != eos (default)
    variant:
      'abc': default ABC
      'eabc': extended ABC with pitch+octave+duration combined
      'beabc': basic extended ABC with only pitch+octave combined
      'cabc': char-level ABC (each character is a token)
    """
    super().__init__(
      entire_strs=entire_strs, 
      vocab_fn=vocab_fn, 
      num_special_tokens=num_special_tokens,
    )
    
    self.abc_type = variant
  
  
  def parse_abc(
    self,
    abc_str:str, 
  ) -> list[str]:
    
    return parse_eabc(
      abc_str=abc_str,
      abc_type=self.abc_type,
    )


  def encode(
    self, 
    abc_str:str
  ) -> list[int]:
    """
    abc_str: abc formatted file as a single string
    """
    words = self.parse_abc(abc_str)
    words = [self.sos_token] + words + [self.eos_token]

    encoded = []

    for w in words:
      idx = self.tok2idx.get(w, self.tok2idx['<unk>'])
      encoded.append(idx)
    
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
    decoded = decoded.replace('<b>', '\n')
    
    return decoded



class ABCBPEVocab:
  def __init__(
    self,
    *,
    vocab_fn:Union[Path,str]=None, 
    num_special_tokens:int=3,
    variant:str='abcbpe',
    **kwargs,
  ):
    """
    num_special_tokens:
      if 1: pad == sos == eos
      if 2: pad != sos == eos
      if 3: pad != sos != eos (default)
    variant:
      'abcbpe': ABC with BPE tokenization (from LEGATO)
    """
    assert num_special_tokens in [1, 2, 3], 'num_special_tokens should be 1, 2 or 3.'
    self.num_special_tokens = num_special_tokens
    self.abc_type = variant
    
    self.tokenizer = Tokenizer.from_file(str(vocab_fn))
    
    self.pad_token, self.sos_token, self.eos_token, special_tokens = self._get_special_tokens()
    self.tokenizer.add_special_tokens([
      AddedToken(t, special=True)
      for t in special_tokens
    ])
    
    self.pad_idx, self.sos_idx, self.eos_idx = [ 
      self.tokenizer.token_to_id(t)
      for t in [self.pad_token, self.sos_token, self.eos_token] 
    ]
    
  
  @property
  def size(self):
    return self.tokenizer.get_vocab_size()
  
  
  @property
  def special_indices(self) -> list[int]:
    return [ self.pad_idx, self.sos_idx, self.eos_idx ]
  
  
  def __call__(self, *args, **kwargs):
    return self.encode(*args, **kwargs)
  
  
  def __len__(self):
    return self.size
  
  
  def _get_special_tokens(self) -> list[str]:
    match self.num_special_tokens:
      case 1:
        special_tokens = ['<|PAD|>']
        pad_token = sos_token = eos_token = '<|PAD|>'
      case 2:
        special_tokens = ['<|PAD|>', '<|BOS|>']
        pad_token = '<|PAD|>'
        sos_token = eos_token = '<|BOS|>'
      case 3:
        special_tokens = ['<|PAD|>', '<|BOS|>', '<|EOS|>']
        pad_token = '<|PAD|>'
        sos_token = '<|BOS|>'
        eos_token = '<|EOS|>'
    
    return pad_token, sos_token, eos_token, special_tokens


  def encode(self, abc_str:str) -> list[int]:
    """
    abc_str: abc formatted file as a single string
    """
    abc_str = eabc_to_abc(abc_str)
    encoded = self.tokenizer.encode(abc_str).ids
    
    encoded = [self.sos_idx] + encoded + [self.eos_idx]
    
    return encoded
  
  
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
    indices = self._pre_decode(indices)
    decoded = self.tokenizer.decode(indices, skip_special_tokens=True)
    
    return decoded



class ABCVocab:
  def __new__(
    cls,
    *,
    entire_strs:str=None, 
    vocab_fn:Union[Path,str]=None, 
    num_special_tokens:int=3,
    variant:str='eabc',
    **kwargs,
  ):
    """
    variant:
      'abc': default ABC
      'eabc': extended ABC with pitch+octave+duration combined
      'beabc': basic extended ABC with only pitch+octave combined
      'abcbpe': ABC with BPE tokenization (from LEGATO)
    """
    if 'abcbpe' in variant:
      return ABCBPEVocab(
        vocab_fn=vocab_fn, 
        num_special_tokens=num_special_tokens,
        variant=variant,
      )
    
    return EABCVocab(
      entire_strs=entire_strs, 
      vocab_fn=vocab_fn, 
      num_special_tokens=num_special_tokens,
      variant=variant, 
    )



VOCAB_DICT = {
  'lmxe': LMXVocab,
  'krn': KERNVocab,
  'abc': ABCVocab,
}