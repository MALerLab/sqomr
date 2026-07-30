import time
import warnings
from pathlib import Path
from collections import defaultdict
import operator

import csv

import numpy as np
import cv2

import torch
from torch.utils.data import DataLoader

import wandb
from tqdm.auto import tqdm

from modules.lmxe.lmxe.LMXEFile import LMXEFile
from modules.lmxe.lmxe.symbolic.MxlFile import MusicXMLFile

from modules.omrdp.omrdp.utils.musescore import run_musescore_converter
from modules.omrdp.omrdp.utils.image import (
  crop_white_space,
  make_background_white,
)

from sqomr import datasets
from sqomr.utils.vocab import LMXVocab
from sqomr.model_zoo import OMRModel
from sqomr.utils import data as data_utils
from sqomr.utils.image import concat_images_vertically
from sqomr.utils.eval import (
  inference_and_calc_omr_ned,
  count_measures,
  get_data_id_from_image_path,
)

warnings.filterwarnings('ignore', module='music21.*')

BEST_MODEL_METRIC = {
  'omr_ned', 'validation_loss', 'validation_acc'
}

VALIDATION_MODE = {
  'tf', 'infer'
}


class Trainer:
  def __init__(
    self,
    *,
    model:OMRModel,
    optimizer:torch.optim.Optimizer, 
    scheduler:torch.optim.lr_scheduler._LRScheduler, 
    loss_fn, 
    train_set, 
    valid_set, 
    collate_fn,
    save_dir:Path|str, 
    vocab:LMXVocab, 
    bucket_config,
    use_fp16:bool,
    batch_size:int,
    max_length:int,
    config,
    wandb_run=None,
    **kwargs,
  ):
    self.model = model
    self.optimizer = optimizer
    self.scheduler = scheduler
    self.loss_fn = loss_fn
    self.train_set = train_set
    self.valid_set = valid_set
    self.collate_fn = collate_fn
    self.vocab = vocab
    self.bucket_config = bucket_config
    self.batch_size = batch_size
    self.config = config

    self.log = config.general.log
    self.wandb_run = wandb_run
    
    self.save_dir = Path(save_dir)
    self.save_dir.mkdir(exist_ok=True, parents=True)
    
    self.valid_out_dir = self.save_dir.parent / 'valid_out'
    self.valid_out_dir.mkdir(exist_ok=True, parents=True)
    
    self.device = config.train_params.device
    self.model.to(self.device)
    
    self.use_fp16 = use_fp16
    if use_fp16:
      self.scaler = torch.amp.GradScaler(device=self.device)
    
    self.max_length = max_length
    self.grad_clip = config.train_params.grad_clip
    
    self.num_iter_per_train_log = config.train_params.num_iter_per_train_log
    self.num_iter_per_validation = config.train_params.num_iter_per_validation
    self.num_cycle_per_validation_infer = config.train_params.num_cycle_per_validation_infer
    self.num_cycle_per_checkpoint = config.train_params.num_cycle_per_checkpoint
    
    self.num_batch_per_iter = config.train_params.num_batch_per_iter
    
    self.train_loader = self.generate_data_loader(train_set, shuffle=True, drop_last=True)
    self.valid_loader = self.generate_data_loader(valid_set, shuffle=False, drop_last=False)
    
    self.best_model_metric_name = self.config.train_params.get('best_model_metric', 'validation_loss')
    
    if self.best_model_metric_name not in BEST_MODEL_METRIC:
      raise ValueError(f"best_model_metric must be one of {BEST_MODEL_METRIC}")
    
    self.best_model_metric = 100
    if self.best_model_metric_name == 'validation_acc':
      self.best_model_metric = 0
    
    self.log_times = config.general.log_times
    
    self.time_log_file = None
    if self.log_times:
      self.time_log_file = open(self.save_dir.parent / 'train_time.log', 'a')
      print("iter_cnt,batch_time,batch_width,forward_time,backward_time", file=self.time_log_file)
    
    # initiallize data loaders
    self.train_loader = self.generate_data_loader(train_set, shuffle=True, drop_last=True)
    self.valid_loader = self.generate_data_loader(valid_set, shuffle=False, drop_last=False)
  
  
  def save_model(self, path):
    torch.save({
      'model': self.model.state_dict(), 
      'optim': self.optimizer.state_dict(),
      'config': self.config,
    }, path)
  
  
  def generate_data_loader(
    self, 
    dataset, 
    shuffle=False, 
    drop_last=False
  ) -> DataLoader:
    if self.bucket_config.use_bucket:
      batch_sampler = getattr(data_utils, self.bucket_config.class_name)(
        lengths=dataset.get_data_lengths(),
        n_buckets=self.bucket_config.n_buckets, # [min, max, step] or int
        shuffle=shuffle,
        batch_size=self.batch_size,
        drop_last=drop_last,
      )
      
      return DataLoader(
        dataset,
        batch_size=1, 
        shuffle=False, 
        drop_last=drop_last,
        collate_fn=self.collate_fn,
        batch_sampler=batch_sampler,
      )
    
    else:
      return DataLoader(
        dataset,
        batch_size=self.batch_size, 
        num_workers=self.config.general.num_workers,
        prefetch_factor=self.config.general.prefetch_factor,
        shuffle=shuffle, 
        drop_last=drop_last,
        collate_fn=self.collate_fn,
      )


  def train_by_num_iter(self, num_iters, current_iter=0):
    generator = iter(self.train_loader)
    
    for iter_cnt in tqdm(range(current_iter, num_iters), dynamic_ncols=True):
      iter_cnt += 1 # 1-indexed
      self.iter_cnt = iter_cnt
      
      self.model.train()
      start_time = time.time()
      
      loss_dict = {
        'total': 0.0,
      }
      for _ in range(self.num_batch_per_iter):
        times_for_log = [f"{iter_cnt}"] # only used if self.log_times is True
        
        try:
          if self.log_times:
            batch_start_time = time.time()
          batch = next(generator)
          if self.log_times:
            batch_time = time.time() - batch_start_time
            times_for_log.append( f"{batch_time:.4f}" )
            times_for_log.append( f"{batch[0].shape[-1]}" ) # batch width
            
        except StopIteration:
          self.train_loader = self.generate_data_loader(
            self.train_set, 
            shuffle=True, 
            drop_last=True, 
          )
          generator = iter(self.train_loader)
          
          if self.log_times:
            batch_start_time = time.time()
          batch = next(generator)
          if self.log_times:
            batch_time = time.time() - batch_start_time
            times_for_log.append( f"{batch_time:.4f}" )
            times_for_log.append( f"{batch[0].shape[-1]}" ) # batch width
        
        if self.log_times:
          forward_start_time = time.time()
        loss, _, l_dict = self._get_loss_pred_from_single_batch(batch)
        if self.log_times:
          forward_time = time.time() - forward_start_time
          times_for_log.append( f"{forward_time:.4f}" )
    
        # calc gradient
        if self.log_times:
          backward_start_time = time.time()
        if self.use_fp16:
          self.scaler.scale(loss).backward()
        else:
          loss.backward()
        if self.log_times:
          backward_time = time.time() - backward_start_time
          times_for_log.append( f"{backward_time:.4f}" )
        
        loss_dict['total'] += l_dict['total']
        
        if self.log_times:
          print(','.join(times_for_log), file=self.time_log_file)
      
      if self.use_fp16:
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()
    
      else:
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.optimizer.step()
    
      self.optimizer.zero_grad()
      
      if self.scheduler is not None:
        self.scheduler.step()
    
      loss_dict['time'] = time.time() - start_time
      loss_dict['lr'] = self.optimizer.param_groups[0]['lr']
      
      loss_dict = self._rename_dict(loss_dict, 'train')
      
      do_log = iter_cnt % self.num_iter_per_train_log == 0
      if self.log and do_log:
        self.wandb_run.log(loss_dict, step=iter_cnt)
      
      # validation
      self.model.eval()
      do_tf_validation = iter_cnt % self.num_iter_per_validation == 0
      do_infer_validation = iter_cnt % (self.num_cycle_per_validation_infer * self.num_iter_per_validation) == 0
      do_save_checkpoint = iter_cnt % (self.num_cycle_per_checkpoint * self.num_iter_per_validation) == 0
      
      if do_tf_validation:
        tf_valid_metric:dict = self.validate(mode='tf')
        
        if self.best_model_metric_name == 'validation_loss':
          self._save_best_model_checkpoint(tf_valid_metric['total'], iter_cnt)
        elif self.best_model_metric_name == 'validation_acc':
          self._save_best_model_checkpoint(tf_valid_metric['acc'], iter_cnt)

        tf_valid_metric:dict = self._rename_dict(tf_valid_metric, 'valid')
        
        if self.log:
          self.wandb_run.log(tf_valid_metric, step=iter_cnt)
        
      if do_infer_validation:
        infer_valid_metric:dict = self.validate(mode='infer')
        
        if self.best_model_metric_name == 'omr_ned':
          self._save_best_model_checkpoint(infer_valid_metric['omr_ned_micro'], iter_cnt)
        
        infer_valid_metric:dict = self._rename_dict(infer_valid_metric, 'valid.inf')
        
        if self.log:
          self.wandb_run.log(infer_valid_metric, step=iter_cnt)
      
      if do_save_checkpoint:
        checkpoint_fname = f'iter{iter_cnt}'
        checkpoint_fname += f"_loss{tf_valid_metric['valid.total']:.4f}" if do_tf_validation else ''
        checkpoint_fname += f"_acc{tf_valid_metric['valid.acc']:.4f}" if do_tf_validation else ''
        checkpoint_fname += f"_omrned{infer_valid_metric['valid.inf.omr_ned_micro']:.4f}" if do_infer_validation else ''
        self.save_model(self.save_dir / f'{checkpoint_fname}.pt')
    
    # close time log file
    if self.log_times:
      self.time_log_file.close()
      
    # save last checkpoint
    self.save_model(self.save_dir / f'last.pt')
  
  
  def _get_loss_pred_from_single_batch(self, batch):
    image, image_mask, input_seq, target, _ = batch
    image = image.to(self.device)
    image_mask = image_mask.to(self.device)
    input_seq = input_seq.to(self.device)
    target = target.to(self.device)
    
    if self.use_fp16 and 'cuda' in self.device:
      with torch.amp.autocast('cuda', dtype=torch.float16):
        logits = self.model(image, image_mask, input_seq)
        loss = self.loss_fn(logits, target)

    else:
      logits = self.model(image, image_mask, input_seq)
      loss = self.loss_fn(logits, target)
    
    loss_dict = { 'total': loss.item() }
    
    return loss, logits, loss_dict


  def validate(
    self,
    *,
    mode, # 'tf' or 'infer'
    external_loader=None
  ):
    
    if external_loader and isinstance(external_loader, DataLoader):
      loader = external_loader
      print('An external loader is used instead of Validation loader')
    else:
      loader = self.valid_loader
    
    if mode == 'tf':
      return self._validate_with_teacher_forcing(loader)
    elif mode == 'infer':
      return self._validate_with_inference(loader)
  
  
  def _get_total_num_correct_guesses(self, logits, token_mask, target):
    probs = torch.softmax(logits, dim=-1)
    prob_with_mask = torch.argmax(probs, dim=-1) * token_mask
    tgt_with_mask = target * token_mask
    num_correct_guess = torch.sum(prob_with_mask == tgt_with_mask) - torch.sum(token_mask == 0)
    num_correct_guess = num_correct_guess.item()
    
    return num_correct_guess
  
  @torch.inference_mode()
  def _validate_with_teacher_forcing(self, loader):
    total_validation_loss = 0
    total_num_correct_guesses = 0
    total_num_tokens = 0
    validation_metric_dict = defaultdict(float)
    
    for batch in tqdm(loader, leave=False, dynamic_ncols=True):
      loss, logits, loss_dict = self._get_loss_pred_from_single_batch(batch)
      
      *_, target, token_mask = batch
      num_tokens = torch.sum(token_mask) 
      target = target.to(self.device) 
      token_mask = token_mask.to(self.device) 
      
      validation_loss = loss.item() * num_tokens
      
      total_validation_loss += validation_loss
      total_num_tokens += num_tokens
      total_num_correct_guesses += self._get_total_num_correct_guesses(logits, token_mask, target)
      
      for key, value in loss_dict.items():
        validation_metric_dict[key] += value * num_tokens
    
    for key in loss_dict.keys():
      validation_metric_dict[key] /= total_num_tokens
    
    validation_metric_dict['acc'] = total_num_correct_guesses / total_num_tokens
    
    return validation_metric_dict

  
  @torch.inference_mode()
  def _validate_with_inference(self, loader):
    encoding = self.config.data.sequence.type # {lmxe, krn, abc}
    level = self.config.data.sequence.level # {partwise, systemwise}
    
    # save inferenced outputs and calculate OMR-NED
    valid_inference_dir = (self.valid_out_dir/f'iter{self.iter_cnt}')
    valid_inference_dir.mkdir(exist_ok=True, parents=True)
    
    omr_ned_metrics, nomdiff_mean = inference_and_calc_omr_ned(
      config=self.config,
      model=self.model,
      vocab=self.vocab,
      dataset=self.valid_set,
      loader=loader,
      device=self.device,
      output_dir=valid_inference_dir,
      include_image_type_in_seg_id=True,
    )
    
    # wandb logging
    log_dict = defaultdict(list)
    log_dict['omr_ned_micro'] = omr_ned_metrics.micro_average_omr_ned
    log_dict['nomdiff'] = nomdiff_mean
    
    num_inference_log = self.config.inference_params.n_inference_log
    
    if num_inference_log < 1:
      return log_dict
    
    with open(omr_ned_metrics.output_file_path, 'r') as f:
      reader = csv.reader(f, delimiter='\t')
      header = next(reader)
      metrics = list(reader)
    
    log_dict['no_success'] = sum( int(row[0]) for row in metrics )
    
    log_table = wandb.Table(
      columns=['iter_cnt', 'data_id', 'OMR-NED', 'NoMDiff', 'Pred', 'GT']
    )
    
    metrics = metrics[:num_inference_log]
    for sucess, image_path, gt_path, pred_path, _, omr_ned, *_ in tqdm(
      metrics,
      desc="Preparing inference logs",
      dynamic_ncols=True
    ):
      data_id = get_data_id_from_image_path(
        image_path=Path(image_path),
        config=self.config,
      )
      
      gt_path = Path(gt_path)
      pred_path = Path(pred_path)
      if encoding == 'lmxe':
        gt_path = gt_path.with_suffix('.lmxe')
        pred_path = pred_path.with_suffix('.lmxe')
      
      if int(sucess) == 0:
        log_table.add_data(
          self.iter_cnt, data_id, 
          None, None, None, None
        )
        continue
      
      omr_ned = float(omr_ned)
      gt_num_measures = count_measures(
        seq=gt_path, 
        encoding=encoding,
        level=level,
      )
      pred_num_measures = count_measures(
        seq=pred_path, 
        encoding=encoding,
        level=level,
      )
      nomdiff = pred_num_measures - gt_num_measures
      
      if encoding == 'lmxe':
        gt = '\n'.join(
          LMXEFile.load(
            gt_path, 
            include_metadata=False
          ).measures
        )
        pred = '\n'.join(
          LMXEFile.load(
            pred_path, 
            include_metadata=False
          ).measures
        )
      
      elif encoding == 'krn':
        if level == 'systemwise':
          gt = gt_path.read_text()
          pred = pred_path.read_text()
        
        elif level == 'partwise': 
          gt_paths = gt_path.parent.glob(f"{gt_path.stem}:*.krn")
          gt_paths = sorted(gt_paths)
          gt = '\n\n'.join(
            Path(p).read_text() 
            for p in gt_paths
          )
          
          pred_paths = pred_path.parent.glob(f"{pred_path.stem}:*.krn")
          pred_paths = sorted(pred_paths)
          pred = '\n\n'.join(
            Path(p).read_text() 
            for p in pred_paths
          )
      
      elif encoding == 'abc':
        gt = gt_path.read_text()
        pred = pred_path.read_text()
      
      log_table.add_data(
        self.iter_cnt, data_id, 
        float(omr_ned), nomdiff, pred, gt
      )
      
      try:
        pred_img = self._render_score_from_inferenced_outputs(
          pred_path, 
          encoding,
          level,
        )
        
        gt_img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        if gt_img.shape[-1] == 1:
          gt_img = cv2.cvtColor(gt_img, cv2.COLOR_GRAY2RGB)
        concat_img = concat_images_vertically(
          images=(gt_img, pred_img),
          margin=10,
          config=self.config,
        )
        
        cv2.imwrite(pred_path.with_suffix('.png'), concat_img)
        
      except Exception as e:
        print(f"Inference: {self.iter_cnt}th iter: Error on rendering {data_id}: ")
        print(e)
        concat_img = np.zeros((10,10,3), dtype=np.uint8)
      
      
      log_dict['pred_image'].append(
        wandb.Image(
          concat_img,
          caption=f"{data_id}"
        )
      )
    
    log_dict['inference_sequences'] = log_table
    
    return log_dict
  
  
  def _save_best_model_checkpoint(self, metric_value:float, iter_cnt:int):
    op = operator.lt # a < b
    if self.best_model_metric_name == 'validation_acc':
      op = operator.gt # a > b
    
    if op(metric_value, self.best_model_metric):
      self.best_model_metric = metric_value
      self.save_model(self.save_dir / f'best.pt')
      print(f"Best model checkpoint saved at iter {iter_cnt} with {self.best_model_metric_name}: {metric_value:.4f}")


  def _rename_dict(self, adict, prefix='train'):
    keys = list(adict.keys())
    for key in keys:
      adict[f'{prefix}.{key}'] = adict.pop(key)
    return dict(adict)


  def _render_score_from_inferenced_outputs(
    self, 
    pred_path:Path|list[Path], 
    encoding:str,
    level:str,
  ):
    
    # render image from decoded outputs
    pred_path = pred_path.with_suffix('.musicxml')
    
    if encoding != 'lmxe':
      from music21 import stream, converter
      import converter21 as c21
      c21.register()
      
      # krn partwise
      # merge partwise kern outputs into single music21 score
      if encoding == 'krn' and level == 'partwise':
        pw_paths = pred_path.parent.glob(f"{pred_path.stem}*.{encoding}")
        pw_paths = sorted(pw_paths)
        
        pw_score = stream.Score()
        for c in pw_paths:
          c = Path(c)
          part = converter.parse(
            c,
            forceSource=True,
            acceptSyntaxErrors=True
          )
          part = part.parts[0]
          pw_score.append(part)
      
      # krn systemwise
      # abc systemwise/partwise
      else:
        pw_score = converter.parse(
          pred_path.with_suffix(f'.{encoding}'),
          forceSource=True,
          acceptSyntaxErrors=True
        )
      
      # save abc/kern as musicxml
      pw_score.write('musicxml', pred_path)
      musicxml = MusicXMLFile.load_musicxml(pred_path)
      musicxml.strip_musicxml()
      musicxml.remove_music21_defaults()
      musicxml.write(pred_path)
    
    if not pred_path.exists():
      raise FileNotFoundError(f"Predicted musicxml file not found: {pred_path}")
    
    # convert merged musicxml to mscx first,
    # this step is necessary to render prediction in single-system layout
    mscx_path = pred_path.with_suffix('.mscx')
    run_musescore_converter(
      pred_path,
      mscx_path,
      './single-system.mss',
      ('--force', ''),
    )
    
    # render mscx to png using MuseScore
    run_musescore_converter(
      mscx_path,
      pred_path.with_suffix('.png'),
      ('--force', ''),
    )
    
    # select second image,
    # first image is empty image w/ empty VBox
    pred_img_paths = pred_path.parent.glob(f"{pred_path.stem}-*.png")
    pred_img_paths = sorted(pred_img_paths)
    pred_img_path = pred_img_paths[-1]
    rendered_image = cv2.imread(
      pred_img_path,
      cv2.IMREAD_UNCHANGED
    )
    rendered_image = make_background_white(rendered_image)
    rendered_image = crop_white_space(rendered_image, ratio=0.001)
    cv2.imwrite(pred_path.with_suffix('.png'), rendered_image)
    
    for i_p in pred_img_paths:
      i_p.unlink() # clean up intermediate images
    
    return rendered_image