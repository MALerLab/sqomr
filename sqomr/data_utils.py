import random
import copy
from collections import defaultdict
from pathlib import Path
from typing import Union, List
import csv

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import transforms

from sklearn.cluster import KMeans

from modules.lmxe.lmxe.LMXEFile import LMXEFile
from modules.omrdp.omrdp.utils.symbolic.abc import eabc_to_abc

from .vocab_utils import VOCAB_DICT, LMXVocab
from . import image_utils


class ImageSequenceBucketSampler(torch.utils.data.Sampler):
  def __init__(self, lengths, n_buckets=6, shuffle=True, batch_size=32, drop_last=False):
    """
    lengths: tuple of lists, [ (image_width, audio_length) ]
    n_buckets: should be int
    """
    super().__init__()
    
    self.shuffle = shuffle
    self.batch_size = batch_size
    self.drop_last = drop_last
    
    assert isinstance(n_buckets, int), "ImageAudio Bucket Smapler's bucket arg should be int"
    
    N_CLUSTERS = n_buckets
    MAX_ITER = 200
    N_INIT = 10
    
    kmeans = KMeans(
      n_clusters=N_CLUSTERS, 
      max_iter=MAX_ITER, 
      n_init=N_INIT, 
      random_state=0
    ).fit(
      np.array( [ (l, w) for w, l in lengths ] )
    )
    
    clusters = [ [] for _ in range(kmeans.n_clusters) ]
    for d_idx, label in enumerate(kmeans.labels_):
      clusters[label].append( d_idx )
    
    self.buckets = dict()
    for i, clst in enumerate(clusters):
      assert len(clst) > 0 # should not be empty
      self.buckets[i] = torch.tensor(clst, dtype=torch.int, device='cpu')
    
    if self.shuffle == True:
      for bucket_k, bucket in self.buckets.items():
        self.buckets[bucket_k] = bucket[torch.randperm(bucket.nelement())]
    
    # batchify
    self.batches = []
    left_overs = []
    
    for bucket in self.buckets.values():
      if len(bucket) < self.batch_size:
        left_overs.append(bucket)
      
      curr_bucket = torch.split(bucket, self.batch_size) # tuple of tensors, ceil(len(bucket) / batch_size)
      
      # drop last
      if (
        self.drop_last == True and
        len(curr_bucket) > 1 and 
        len(curr_bucket[-1]) < len(curr_bucket[-2])
      ):
        curr_bucket = curr_bucket[:-1]
      
      self.batches += curr_bucket
    
    if len(left_overs) > 0:
      left_overs = torch.cat(left_overs)
      left_over_batches = torch.split(left_overs, self.batch_size)
      
      if (
        self.drop_last == True and
        len(curr_bucket) > 1 and 
        len(curr_bucket[-1]) < len(curr_bucket[-2])
      ):
        left_over_batches = left_over_batches[:-1]
      
      self.batches += left_over_batches
    
    self.length = len(self.batches)
    
    if self.shuffle == True:
      random.shuffle(self.batches)
  
  def __iter__(self):
    for i in range(self.length):
      yield self.batches[i].tolist()
  
  def __len__(self):
    return self.length



class ImageSequenceCollator:
  def __init__(
    self, 
    *,
    sequence_pad_value, 
    img_pad_value, 
    max_image_height,
    **kwargs
  ):
    self.sequence_pad_value = sequence_pad_value
    self.img_pad_value = img_pad_value
    self.max_image_height = max_image_height
  

  def __call__(self, batch):
    images, sequences = zip(*batch)
    input_sequences, target_sequences = zip(*sequences)
    
    padded_images = []
    padded_image_masks = []
    
    # pad images
    max_image_width = max([img.shape[2] for img in images])
    
    for img in images:
      c, h, w = img.shape
      x_pad_len = max(0, max_image_width - w)
      y_pad_len = max(0, self.max_image_height - h)
      y_pad_top = y_pad_len // 2
      y_pad_bot = y_pad_len - y_pad_top
      
      assert y_pad_len + h <= self.max_image_height, "Image height after padding should not exceed target height."
      
      img_pad_mask = torch.ones_like(img, dtype=torch.bool)
      
      # pad x
      img_pad = torch.cat([
        img, 
        torch.ones([1, h, x_pad_len]) * self.img_pad_value
      ], dim=2)
      img_pad_mask = torch.cat([
        img_pad_mask,
        torch.zeros([1, h, x_pad_len], dtype=torch.bool)
      ], dim=2)

      # pad y
      img_pad = torch.cat([
        torch.ones([1, y_pad_top, max_image_width]) * self.img_pad_value,
        img_pad,
        torch.ones([1, y_pad_bot, max_image_width]) * self.img_pad_value,
      ], dim=1)
      img_pad_mask = torch.cat([
        torch.zeros([1, y_pad_top, max_image_width], dtype=torch.bool),
        img_pad_mask,
        torch.zeros([1, y_pad_bot, max_image_width], dtype=torch.bool),
      ], dim=1)
      
      padded_images.append(img_pad)
      padded_image_masks.append(img_pad_mask)
    
    padded_input_sequences = []
    padded_target_sequences = []
    padded_input_sequence_masks = []
    
    # pad lmx tokens
    max_sequence_length = max(len(input_seq) for input_seq in input_sequences)
    
    for input_seq, target_seq in zip(input_sequences, target_sequences):
      pad_len = max(0, max_sequence_length - len(input_seq))
      
      padded_input_sequences.append(
        torch.cat([
          input_seq, 
          torch.ones(pad_len, dtype=torch.long) * self.sequence_pad_value
        ])
      )
      padded_target_sequences.append(
        torch.cat([
          target_seq, 
          torch.ones(pad_len, dtype=torch.long) * self.sequence_pad_value
        ])
      )
      padded_input_sequence_masks.append(
        torch.cat([
          torch.ones(len(input_seq), dtype=torch.bool), 
          torch.zeros(pad_len, dtype=torch.bool)
        ])
      )
    
    return torch.stack(padded_images), torch.stack(padded_image_masks), torch.stack(padded_input_sequences), torch.stack(padded_target_sequences), torch.stack(padded_input_sequence_masks)



class _BaseScoreDataset(Dataset):
  """Base class for all score datasets. Handles image/token loading,
  on-memory/on-the-fly storage, augmentation, and sampling."""

  def __init__(
    self,
    *,
    data_path_list:list[tuple[Path|str,Path|str]],
    data_length_list:list[tuple[int,int]],
    max_sequence_length:int,
    vocab,
    max_image_width:int|None=None,
    augment:bool=False,
    on_memory:bool=False,
    invert_image:bool=False,
    check_distorted:bool=False,
    is_train:bool=False,
    data_config=None,
  ):
    self.data_path_list = data_path_list
    self.data_length_list = data_length_list
    self.vocab = vocab
    self.max_sequence_length = max_sequence_length
    self.max_image_width = max_image_width
    self.augment = augment
    self._on_memory = on_memory
    self._invert_image = invert_image
    self._check_distorted = check_distorted
    self.is_train = is_train
    self.data_config = data_config

    # Image transforms
    img_load_transform = [
      transforms.ToTensor(),
      transforms.Grayscale(num_output_channels=1),
    ]
    
    if max_image_width is not None:
      img_load_transform += [
        transforms.Lambda(lambda x: x[:, :max_image_width])
      ]
    
    self.img_load_transform = transforms.Compose(img_load_transform)
    
    self.img_invert_transform = transforms.Compose([
      transforms.Lambda(lambda x: 1 - x),  # invert
    ])

    # Sampling setup
    self._setup_sampling()

    # On-memory preloading
    if on_memory:
      self._load_data_to_memory()


  def _setup_sampling(self):
    if (
      self.is_train and 
      self.data_config is not None and 
      hasattr(self.data_config, 'sample_ratio')
    ):
      self.sample_ratio = self.data_config.sample_ratio
      assert len(self.data_path_list) == sum(d for d, _ in self.sample_ratio), \
      "data_path_list length should match the sum of dataset lengths in sample_ratio."
    
    else:
      self.sample_ratio = [(len(self.data_path_list), 1)]
      
    self.idx_bounds, self.total_length = self._calc_idx_bounds()


  def _calc_idx_bounds(self):
    """
    Calculate index bounds for each dataset segment based on sample ratios.
    Returns a list of tuples: [(dataset_len, start_idx, end_idx)]
    """
    idx_bounds = []
    total_length = 0
    
    for dataset_len, ratio in self.sample_ratio:
      start_idx = total_length
      end_idx = start_idx + ( dataset_len * ratio ) 
      idx_bounds.append((dataset_len, start_idx, end_idx))
      
      total_length += ( dataset_len * ratio )
    
    self.idx_bounds = idx_bounds
    self.total_length = total_length
    
    return idx_bounds, total_length


  def _calc_idx(self, idx):
    acc_dataset_len = 0
    
    for dataset_len, start_idx, next_start_idx in self.idx_bounds:
      if start_idx <= idx < next_start_idx:
        return (idx - start_idx) % dataset_len + acc_dataset_len
      
      acc_dataset_len += dataset_len
    
    raise IndexError(f"Index out of range: {idx}. Valid range is 0 to {self.total_length - 1}.")
  

  def _load_image(self, image_path, as_tensor=True, invert=None):
    img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    
    if as_tensor:
      img = self.img_load_transform(img)
    
    if invert is None:
      invert = self._invert_image
    
    if invert:
      img = self.img_invert_transform(img)
    
    return img
  

  def _read_sequence_file(self, sequence_path):
    """Read a sequence file and return the string representation.
    Override in subclasses for different sequence formats (LMXE, kern, etc.)."""
    raise NotImplementedError("Subclasses must implement _read_sequence_file method.")


  def _encode_sequence(self, sequence_str:str)->tuple[list[int],list[int]]:
    tokens:list[int] = self.vocab(sequence_str)
    tokens = torch.tensor(tokens, dtype=torch.long)
    
    x = tokens[:-1]  # sos + tokens
    y = tokens[1:]    # tokens + eos
    
    input_seq_len = len(x) - 1 # excluding sos
    
    if input_seq_len > self.max_sequence_length:
      x = x[:self.max_sequence_length]
      y = y[:self.max_sequence_length]
    
    return x, y


  def _load_sequence(self, sequence_path:Path|str)->tuple[list[int],list[int]]:
    sequence_str = self._read_sequence_file(sequence_path)
    return self._encode_sequence(sequence_str)


  def _load_data_to_memory(self):
    print("Loading data to memory...")
    self.on_memory_data = []
    
    for img_path, sequence_path in tqdm(self.data_path_list):
      img = self._load_image(img_path)
      sequence = self._load_sequence(sequence_path)
      
      self.on_memory_data.append((img, sequence))


  def _should_augment(self, real_idx):
    if not self.augment:
      return False
    
    if self._check_distorted:
      img_path = self.data_path_list[real_idx][0]
      if '_distorted_' in str(img_path):
        return False
    
    return True


  def _transform_image(self, img):
    """Hook for per-item image transformation before augmentation."""
    return img


  def get_random_augmentation(self):
    augmentations = []
    is_applied = image_utils.is_applied

    # horizontal shift, (-8, 8) pixels
    if is_applied(0.5):
      augmentations.append(
        transforms.Lambda( lambda x: image_utils.random_horizontal_shift(x, 8) )
      )
    # rotation, [-1, 1] degrees
    if is_applied(0.5):
      augmentations.append(
        transforms.Lambda( lambda x: image_utils.random_rotate(x, 1.) )
      )
    # vertical shift, [-4, 4] pixels
    if is_applied(0.5):
      augmentations.append(
        transforms.Lambda( lambda x: image_utils.random_vertical_shift(x, 4) )
      )
    # erosion / dilatation
    if is_applied(0.5):
      augmentations.append(
        transforms.Lambda( lambda x: image_utils.random_erosion_dilatation(x) )
      )
    # neihborhood pixel negation (3*3 window)
    if is_applied(0.5):
      augmentations.append(
        transforms.Lambda( lambda x: image_utils.random_local_pixel_negation(x, 0.2) )
      )
    # global pixel negation
    if is_applied(0.5):
      augmentations.append(
        transforms.Lambda( lambda x: image_utils.random_global_pixel_negation(x, 0.01) )
      )
    # adjust contrast, by factor [-1, 1]
    if is_applied(0.5):
      augmentations.append(
        transforms.Lambda( lambda x: image_utils.random_adjust_contrast(x, -1., 1.) )
      )
    # adjust brightness, by delta [-0.5, 0.2]
    if is_applied(0.5):
      augmentations.append(
        transforms.Lambda(lambda x: image_utils.random_adjust_brightness(x, -0.5, 0.2))
      )

    return transforms.Compose(augmentations)


  def augment_image(self, img):
    return self.get_random_augmentation()(img)


  def __len__(self):
    return self.total_length


  def __getitem__(self, idx):
    real_idx = self._calc_idx(idx)

    if self._on_memory:
      img, sequence = self.on_memory_data[real_idx]
    else:
      img_path, sequence_path = self.data_path_list[real_idx]
      img = self._load_image(img_path)
      sequence = self._load_sequence(sequence_path)

    # hook for per-item image transformation before augmentation
    # future proofing
    # currently do nothing
    img = self._transform_image(img) 

    if self._should_augment(real_idx):
      img = self.augment_image(img)

    return img, sequence


  def get_raw_data(self, idx, as_tensor=True):
    img_path, sequence_path = self.data_path_list[idx]
    
    img = self._load_image(img_path, as_tensor=as_tensor, invert=False)
    sequence = self._load_sequence(sequence_path)
    
    return img, sequence


  def get_data_path(self, idx):
    return self.data_path_list[idx]


  def get_data_lengths(self):
    return self.data_length_list



# ============================================================
# Dataset classes (thin wrappers preserving original APIs)
# ============================================================

class OMRDataset(_BaseScoreDataset):
  def __init__(
    self,
    *,
    data_path_list,
    data_length_list,
    max_sequence_length,
    vocab,
    max_image_width=None,
    augment=False,
    on_memory=False,
    invert_image=False,
    check_distorted=False,
    is_train=False,
    data_config=None,
  ):
    super().__init__(
      data_path_list=data_path_list,
      data_length_list=data_length_list,
      max_sequence_length=max_sequence_length,
      vocab=vocab,
      max_image_width=max_image_width,
      augment=augment,
      on_memory=on_memory,
      invert_image=invert_image,
      check_distorted=check_distorted,
      is_train=is_train,
      data_config=data_config,
    )
  
  
  def _read_sequence_file(self, token_path):
    token_path = Path(token_path)
    encoding = self.data_config.sequence.type
    
    if encoding == 'lmxe':
      lmxe = LMXEFile.load(token_path)
      return ' '.join(lmxe.measures)
    
    elif 'krn' in encoding:
      return token_path.read_text(encoding='utf-8')
    
    elif 'abc' in encoding:
      abc_str = token_path.read_text(encoding='utf-8')
      if (
        self.data_config.sequence.variant == 'abcbpe' and 
        token_path.suffix == '.eabc'
      ):
        abc_str = eabc_to_abc(abc_str)
      
      return abc_str


# For Inference
# only loads images
# no augmentation
class OMRInferenceDataset(Dataset):
  def __init__(
    self,
    *,
    data_path_list:list[Path|str],
    max_image_width:int|None=None,
    on_memory:bool=False,
    invert_image:bool=False,
    **kwargs,
  ):
    self.data_path_list = data_path_list
    self.max_image_width = max_image_width
    self._on_memory = on_memory

    # Image transforms
    img_load_transform = [
      transforms.ToTensor(),
      transforms.Grayscale(num_output_channels=1),
    ]
    
    if max_image_width is not None:
      img_load_transform += [
        transforms.Lambda(lambda x: x[:, :max_image_width]),
      ]
    
    if invert_image:
      img_load_transform += [
        transforms.Lambda(lambda x: 1 - x),
      ]
    
    self.transform = transforms.Compose(img_load_transform)

    # On-memory preloading
    if on_memory:
      self._load_data_to_memory()
  
  
  def _load_image(self, image_path):
    img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    img_tensor = self.transform(img)
    
    return img_tensor
  
  
  def _load_data_to_memory(self):
    print("Loading data to memory...")
    self.on_memory_data = []
    
    for img_path in tqdm(self.data_path_list):
      self.on_memory_data += [
        self._load_image(img_path),
      ]
  
  
  def __len__(self):
    return len(self.data_path_list)
  
  
  def __getitem__(self, idx):
    
    if self._on_memory:
      img = self.on_memory_data[idx]
    else:
      img_path = self.data_path_list[idx]
      img = self._load_image(img_path)
    
    # return dummy input and target sequences 
    # for collator compatibility
    return img, (torch.tensor([]), torch.tensor([])) 

  
  def get_raw_data(self, idx):
    img_path = self.data_path_list[idx]
    return torch.tensor( cv2.imread(img_path, cv2.IMREAD_COLOR) ), None
  
  
  def get_data_path(self, idx):
    return self.data_path_list[idx]



# ============================================================
# Base DatasetMaker
# ============================================================

class _BaseDatasetMaker:
  """Base class for all dataset makers. Handles common initialization,
  data preparation, and debug sampling."""

  def __init__(
    self,
    *,
    data_dir, 
    metadata_dirname, 
    image_height, 
    max_sequence_length, 
    num_special_tokens, 
    data_config, 
    **kwargs
  ):
    self.data_dir = Path(data_dir)
    self.metadata_dir = Path(metadata_dirname)
    self.image_height = image_height
    self.max_sequence_length = max_sequence_length
    self.num_special_tokens = num_special_tokens
    self.data_config = data_config
    
    self.vocab = self._init_vocab()


  def _init_vocab(self):
    encoding = self.data_config.sequence.type
    variant = self.data_config.sequence.variant
    VocabClass = VOCAB_DICT.get(encoding, LMXVocab)
    vocab_fn = self.metadata_dir / f'{encoding}_{variant}-vocabulary.txt'
    
    if self.data_config.sequence.variant == 'abcbpe':
      vocab_fn = vocab_fn.with_suffix('.json')
    
    self.vocab = VocabClass(
      vocab_fn=vocab_fn,
      variant=variant,
      num_special_tokens=self.num_special_tokens,
    )
    
    return self.vocab


  def _prepare_data(self, csv_file):
    """
    Default CSV-based data preparation with path construction.
    """
    df = pd.read_csv(self.metadata_dir / csv_file, delimiter='\t')

    encoding = self.data_config.sequence.type
    level = self.data_config.sequence.level
    variant = self.data_config.sequence.variant
    
    metadata = df[
      ['sub_directory_path', 'seg_id', 'img_type', 'img_size', f'{variant}_len']
    ].values.tolist()
    
    data_path_list = []
    data_length_list = []
    for sub_directory_path, seg_id, img_type, img_size, seq_len in metadata:
      seg_dir = self.data_dir / sub_directory_path
      
      image_path = seg_dir / 'images' / img_type / level / f'{seg_id}.png'
      
      if encoding == 'lmxe':
        sequence_path = seg_dir / encoding / img_type / level / f'{seg_id}.{variant}'
      elif encoding == 'krn':
        sequence_path = seg_dir / encoding / img_type / level / f'{seg_id}.ekrn'
      elif encoding == 'abc':
        sequence_path = seg_dir / encoding / img_type / level / f'{seg_id}.eabc'
      
      not_exists_cnt = 0
      
      if image_path.exists() and sequence_path.exists():
        data_path_list.append((image_path, sequence_path))
        
        img_h, img_w = img_size.split('x')
        img_w = int(img_w)
        seq_len = int(seq_len)
        
        data_length_list.append((img_w, seq_len))
      else:
        not_exists_cnt += 1
      
      if not_exists_cnt > 0:
        print(f"WARNING: DATASET: cannot found {not_exists_cnt} samples")
    
    return data_path_list, data_length_list


  def _sample_debug_data(self, data_path_list, data_length_list, is_train=False):
    """Sample a small subset of data for debugging purposes."""
    zipped_data = list(zip(data_path_list, data_length_list))

    if not is_train:
      debug_len = self.data_config.get('debug_len', 100)
      sl = zipped_data[:debug_len]
      
      return *tuple(zip(*sl)), None
    
    data_slices = []
    length_slices = []
    last_end = 0

    for dataset_len, ratio in self.data_config.sample_ratio:
      sl = zipped_data[last_end:last_end + dataset_len]
      sl = random.sample(sl, self.data_config.debug_len)

      ndata, nlengths = list(zip(*sl))
      data_slices += ndata
      length_slices += nlengths

      last_end += dataset_len

    dconf = copy.deepcopy(self.data_config)
    dconf.sample_ratio = [
      (self.data_config.debug_len, ratio)
      for _, ratio in self.data_config.sample_ratio
    ]
    
    return data_slices, length_slices, dconf



# ============================================================
# DatasetMaker classes (thin subclasses preserving original APIs)
# ============================================================

class OMRDatasetMaker(_BaseDatasetMaker):
  def __init__(
    self,
    *,
    data_dir, 
    metadata_dirname,
    image_height, 
    max_sequence_length, 
    num_special_tokens, 
    data_config, 
    **kwargs
  ):
    super().__init__(
      data_dir=data_dir, 
      metadata_dirname=metadata_dirname, 
      image_height=image_height, 
      max_sequence_length=max_sequence_length, 
      num_special_tokens=num_special_tokens, 
      data_config=data_config, 
      **kwargs
    )
  
  def get_datasets(self, on_memory:bool=True):
    train_data_list, train_data_length_list = self._prepare_data('train-segments.tsv')
    valid_data_list, valid_data_length_list = self._prepare_data('valid-segments.tsv')

    if self.data_config.debug:
      train_data_list, train_data_length_list, self.data_config = self._sample_debug_data(
        train_data_list, 
        train_data_length_list, 
        is_train=True
      )
      valid_data_list, valid_data_length_list, _ = self._sample_debug_data(
        valid_data_list, 
        valid_data_length_list,
        is_train=False 
      )
    
    train_dataset = OMRDataset(
      data_path_list=train_data_list,
      data_length_list=train_data_length_list,
      max_sequence_length=self.max_sequence_length,
      vocab=self.vocab,
      on_memory=self.data_config.on_memory,
      augment=self.data_config.image.augment,
      invert_image=self.data_config.image.invert,
      is_train=True,
      data_config=self.data_config,
    )
    valid_dataset = OMRDataset(
      data_path_list=valid_data_list,
      data_length_list=valid_data_length_list,
      max_sequence_length=self.max_sequence_length,
      vocab=self.vocab,
      on_memory=self.data_config.on_memory,
      augment=False,
      invert_image=self.data_config.image.invert,
      is_train=False,
      data_config=self.data_config,
    )
    
    return train_dataset, valid_dataset, None
  
  
  def get_single_data_split(self, split:str, augment:bool=False, debug:bool=False):
    split_data_list, split_data_length_list = self._prepare_data(f'{split}-segments.tsv')

    if debug:
      split_data_list, split_data_length_list, _ = self._sample_debug_data(
        split_data_list, 
        split_data_length_list,
        is_train=augment,
      )

    split_dataset = OMRDataset(
      data_path_list=split_data_list,
      data_length_list=split_data_length_list,
      max_sequence_length=self.max_sequence_length,
      vocab=self.vocab,
      on_memory=self.data_config.on_memory,
      augment=augment,
      invert_image=self.data_config.image.invert,
      is_train=augment,
      data_config=self.data_config,
    )
    
    return split_dataset
