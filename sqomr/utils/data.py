import random
import numpy as np
import torch
from sklearn.cluster import KMeans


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