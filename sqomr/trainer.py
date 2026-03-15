import time
import warnings
import subprocess
from types import SimpleNamespace
from pathlib import Path
import shutil
from collections import defaultdict, Counter

import csv

import numpy as np
import cv2

import torch
from torch.utils.data import DataLoader, Subset

import wandb
from tqdm.auto import tqdm

import converter21 as c21
from music21 import converter

from . import data_utils
from .vocab_utils import LMXVocab
from .model_zoo import OMRModel
from .train_utils import (
  remove_consecutive_duplicates, 
  get_data_id_from_image_path,
  crop_white_space,
  make_background_white,
  concat_images_vertically,
  count_measures, 
  sum_partwise_omr_ned,
)

from modules.lmxe.lmxe import delinearize_lmxe
from modules.lmxe.lmxe.utils import split_tokens_by_key_token, single_line_to_multi_line_lmxe
from modules.lmxe.lmxe.evaluation import calc_omr_ned
from modules.lmxe.lmxe.LMXEFile import LMXEFile, LMXEMetadata
from modules.lmxe.lmxe.symbolic.MxlFile import MusicXMLFile

from modules.omrdp.omrdp.utils.musescore import run_musescore_converter


warnings.filterwarnings('ignore', module='music21.*')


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
    self.infer = config.general.infer
    
    self.wandb_run = wandb_run

    self.train_loader = self.generate_data_loader(train_set, shuffle=True, drop_last=True)
    self.valid_loader = self.generate_data_loader(valid_set, shuffle=False, drop_last=False)

    self.save_dir = Path(save_dir)
    self.save_dir.mkdir(exist_ok=True, parents=True)

    if self.infer:
      self.valid_out_dir = self.save_dir.parent / 'valid_out'
      self.valid_out_dir.mkdir(exist_ok=True, parents=True)
    
    self.device = config.train_params.device
    self.model.to(self.device)

    self.use_fp16 = use_fp16
    if use_fp16:
      self.scaler = torch.cuda.amp.GradScaler()
    
    self.max_length = max_length
    self.grad_clip = config.train_params.grad_clip
    
    self.num_iter_per_train_log = config.train_params.num_iter_per_train_log
    self.num_iter_per_validation = config.train_params.num_iter_per_validation
    self.num_iter_per_inference = config.train_params.num_iter_per_inference
    self.num_iter_per_checkpoint = config.train_params.num_iter_per_checkpoint
    
    self.num_batch_per_iter = config.train_params.num_batch_per_iter
    
    self.n_inference = config.inference_params.n_inference
    self.beam_size = config.inference_params.get('beam_size', 1)
    
    self.infer_table = None
    if self.wandb_run and self.log and self.infer:
      self.infer_table = wandb.Table(columns=['iter_cnt', 'data_id', 'OMR-NED', 'NoMDiff', 'Pred', 'GT'])
    
    self.training_loss = []
    self.validation_loss = []
    self.validation_acc = []
    
    self.best_valid_loss = 100
    
    self.log_times = config.general.log_times
    
    self.time_log_file = None
    if self.log_times:
      self.time_log_file = open(self.save_dir.parent / 'train_time.log', 'a')
      print("iter_cnt,batch_time,batch_width,forward_time,backward_time", file=self.time_log_file)
  
  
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
    
    for iter_cnt in tqdm(range(current_iter, num_iters)):
      iter_cnt += 1 # 1-indexed
      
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
      
      if self.log and iter_cnt % self.num_iter_per_train_log == 0:
        self.wandb_run.log(loss_dict, step=iter_cnt)
      
      if iter_cnt % self.num_iter_per_validation == 0:
        self.model.eval()
        validation_metric_dict = self.validate()
        validation_loss = validation_metric_dict['loss']
        validation_metric_dict = self._rename_dict(validation_metric_dict, 'valid')

        if validation_loss < self.best_valid_loss:
          self.best_valid_loss = validation_loss
          self.save_model(self.save_dir / f'best.pt')
          print(f"Best validation loss {validation_loss:.4f} model checkpoint saved at {self.save_dir / 'best.pt'}")

        if self.log:
          self.wandb_run.log(validation_metric_dict, step=iter_cnt)
        
      if self.infer and iter_cnt % self.num_iter_per_inference == 0:
        self.model.eval()
        self.inference_and_log(iter_cnt)
      
      if iter_cnt % self.num_iter_per_checkpoint == 0:
        self.save_model(self.save_dir / f'iter{iter_cnt}_loss{validation_loss:.4f}.pt')
        print(f"Checkpoint : {iter_cnt}-th iter : valid loss {validation_loss:.4f} : {self.save_dir / f'iter{iter_cnt}_loss{validation_loss:.4f}.pt'}")
    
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
  
  
  def _get_num_correct_guess_from_logits(self, logits, token_mask, target):
    probs = torch.softmax(logits, dim=-1)
    prob_with_mask = torch.argmax(probs, dim=-1) * token_mask
    shifted_tgt_with_mask = target * token_mask
    num_correct_guess = torch.sum(prob_with_mask == shifted_tgt_with_mask) - torch.sum(token_mask == 0)
    num_correct_guess = num_correct_guess.item()
    
    return num_correct_guess


  @torch.inference_mode()
  def validate(self, external_loader=None):
    if external_loader and isinstance(external_loader, DataLoader):
      loader = external_loader
      print('An external loader is used instead of Validation loader')
    else:
      loader = self.valid_loader
    
    total_validation_loss = 0
    total_num_correct_guess = 0
    total_num_tokens = 0
    validation_metric_dict = defaultdict(float)
    
    for batch in tqdm(loader, leave=False):
      loss, logits, loss_dict = self._get_loss_pred_from_single_batch(batch)
      
      *_, target, token_mask = batch
      num_tokens = torch.sum(token_mask) 
      target = target.to(self.device) 
      token_mask = token_mask.to(self.device) 
      
      validation_loss = loss.item() * num_tokens
      
      total_validation_loss += validation_loss
      total_num_tokens += num_tokens
      total_num_correct_guess += self._get_num_correct_guess_from_logits(logits, token_mask, target)
      
      for key, value in loss_dict.items():
        validation_metric_dict[key] += value * num_tokens
    
    for key in validation_metric_dict.keys():
      validation_metric_dict[key] /= total_num_tokens
    
    validation_metric_dict['loss'] = total_validation_loss / total_num_tokens
    validation_metric_dict['acc'] = total_num_correct_guess / total_num_tokens
    
    return validation_metric_dict


  def _rename_dict(self, adict, prefix='train'):
    keys = list(adict.keys())
    for key in keys:
      adict[f'{prefix}.{key}'] = adict.pop(key)
    return dict(adict)


  def _render_score_from_inferenced_outputs(self, pred_path:Path|list[Path], encoding:str, iter_cnt, data_id):
    # render image from decoded outputs
    pred_path = pred_path.with_suffix('.musicxml')
    
    try:
      if encoding == 'krn':
        from music21 import stream, converter
        import converter21 as c21
        c21.register()
        
        pw_krn_paths = pred_path.parent.glob(f"{pred_path.stem}*.krn")
        pw_krn_paths = sorted(pw_krn_paths)
        
        krn = stream.Score()
        for c in pw_krn_paths:
          c = Path(c)
          part = converter.parse(
            c,
            forceSource=True,
            acceptSyntaxErrors=True
          )
          part = part.parts[0]
          krn.append(part)
        
        krn.write('musicxml', pred_path)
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
    
    except Exception as e:
      print(f"Inference: {iter_cnt}th iter: Error on rendering {data_id}: ")
      print(e)
      
      return None
  

  @torch.inference_mode()
  def inference_and_log(self, iter_cnt):
    self.model.eval()
    
    # is seq partwise? what seq type?
    encoding = self.config.data.sequence.type # {lmxe, krn, abc}
    level = self.config.data.sequence.level # {partwise, systemwise}
    
    is_krn = encoding == 'krn'
    is_lmx = encoding == 'lmxe'
    
    num_inference = self.n_inference
    
    num_inference_log = self.config.inference_params.n_inference_log
    
    log_dict = defaultdict(list)
    
    inferenced_lmx_table = None
    if self.infer_table:
      inferenced_lmx_table = wandb.Table(
        columns=self.infer_table.columns,
        data=self.infer_table.data
      )
    
    # get data id and infer tags
    input_image_list = [] # list of (data_id, image_path)
    for i in range(num_inference_log):
      image_path, _ = self.valid_set.get_data_path(i)
      # data_id: <composer/score>:<seg_id>
      data_id = get_data_id_from_image_path(
        image_path=image_path,
        config=self.config,
      )
      
      input_image_list.append( (data_id, image_path) )
      
      log_dict['input_image'].append(
        wandb.Image(
          self.valid_set.get_raw_data(i)[0].cpu().numpy(), 
          caption=f"{data_id}"
        )
      )
    
    # for partwise samples, 
    # log the systemwise input image for reference
    if level == 'partwise':
      input_image_list_dedup = remove_consecutive_duplicates(
        input_image_list,
        get_item=lambda x: x[0], # dedupe by data_id only
      )
      
      log_dict['input_image'] = [
        wandb.Image(
          cv2.imread(
            image_path.parent.parent / 'systemwise' / (data_id.split('/')[-1] +'.png'),
            cv2.IMREAD_UNCHANGED
          ),
          caption=f"{data_id}"
        )
        for data_id, image_path in input_image_list_dedup
      ]
    
    # get inference loader for batch inference
    infer_set = Subset(self.valid_set, range(num_inference))
    infer_loader = self.generate_data_loader(infer_set, shuffle=False, drop_last=False)
    
    # batch inference lmx from input image
    start_time = time.time()
    total_gt = []
    total_pred = []
    for batch in infer_loader:
      input_imgs, _, gt, *_ = batch
      input_imgs = input_imgs.to(self.device)
      pred = self.model.inference(input_img=input_imgs)
      total_pred += pred.to('cpu', dtype=torch.long).tolist()
      total_gt += gt.to(dtype=torch.long).tolist()
    
    print(f"Inference: {iter_cnt}th iter: Time: {time.time() - start_time:.4f}")
    
    # save inferenced lmx and calculate OMR-NED
    valid_inference_dir = (self.valid_out_dir/f'iter{iter_cnt}')
    valid_inference_dir.mkdir(exist_ok=True, parents=True)
    
    valid_inference_gt_dir = valid_inference_dir / 'gt'
    valid_inference_gt_dir.mkdir(exist_ok=True)
    valid_inference_pred_dir = valid_inference_dir / 'pred'
    valid_inference_pred_dir.mkdir(exist_ok=True)
    
    start_time = time.time()
    
    image_paths = [] # list of image paths
    gt_paths = [] # list of (lmx_path, musicxml_path)
    pred_paths = [] # list of (lmx_path, musicxml_path)
    nomdiff_list = []
    table_data_temp = []
    
    for i in range(num_inference):
      # get segment filename
      image_path, gt_path = self.valid_set.get_data_path(i)
      image_paths.append(image_path)
      
      data_type = image_path.parent.parent.stem # { synthetic, scanned }
      seg_fname = ':'.join([data_type, gt_path.name])
      if is_krn:
        seg_fname = ':'.join([data_type, gt_path.stem+'.krn'])
      
      # decode ground truth
      gt = total_gt[i]
      gt_decoded = self.vocab.decode(gt)
      
      # decode infered outputs
      pred = total_pred[i]
      pred_decoded = self.vocab.decode(pred)
      
      # get number of measure differences
      gt_num_measures = count_measures(gt_decoded, is_krn=is_krn)
      pred_num_measures = count_measures(pred_decoded, is_krn=is_krn)
      nomdiff = pred_num_measures - gt_num_measures
      
      nomdiff_list.append(abs(nomdiff))
      
      # convert single-line to multi-line LMXE
      if is_lmx:
        gt_decoded = single_line_to_multi_line_lmxe(gt_decoded)
        pred_decoded = single_line_to_multi_line_lmxe(pred_decoded)
      
      # save gt, pred
      gt_path = valid_inference_gt_dir / seg_fname
      gt_eval_path = gt_path.with_suffix('.musicxml')
      if is_krn:
        gt_eval_path = gt_path
      gt_path = ( gt_path, gt_eval_path )
      gt_paths.append(gt_path)
      
      pred_path = valid_inference_pred_dir / seg_fname
      pred_eval_path = pred_path.with_suffix('.musicxml')
      if is_krn:
        pred_eval_path = pred_path
      pred_path = ( pred_path, pred_eval_path )
      pred_paths.append(pred_path)
      
      for (tok_fmt_path, eval_fmt_path), decoded in [ 
        (gt_path, gt_decoded), 
        (pred_path, pred_decoded) 
      ]:
        if is_lmx:
          measures = decoded.split('\n')
          lmxe = LMXEFile(measures=measures)
          lmxe.write(tok_fmt_path)
          
          musicxml = delinearize_lmxe(lmxe)
          musicxml.write(eval_fmt_path)
        
        elif is_krn:
          with open(tok_fmt_path, 'w', encoding='utf-8') as f:
            f.write(decoded)
          # save converted musicxml
          try:
            c21.register()
            krn = converter.parse(
              tok_fmt_path,
              forceSource=True,
              acceptSyntaxErrors=True
            )
            krn.write('musicxml', tok_fmt_path.with_suffix('.musicxml'))
          except Exception as e:
            print(f"Error converting krn to musicxml for {tok_fmt_path}: {e}")
      
      if i < num_inference_log:
        data_id = input_image_list[i][0]
        table_data_temp.append( (iter_cnt, data_id, nomdiff, pred_decoded, gt_decoded) )
    
    # calculate OMR-NED, NoMDiff
    nomdiff_mean = sum(nomdiff_list) / len(nomdiff_list)
    
    metrics = calc_omr_ned(
      image_paths,
      self.max_length,
      [ eval_fmt_path for _, eval_fmt_path in pred_paths ], 
      [ eval_fmt_path for _, eval_fmt_path in gt_paths ], 
      valid_inference_dir / f'omr_ned.tsv',
    )
    
    # re-calc OMR-NED, NoMDiff system-wise
    if level == 'partwise':
      metrics = sum_partwise_omr_ned(
        omr_ned_metrics=metrics, 
        config=self.config,
        seq_type=encoding,
      )
      
      # merge table_data_temp accordingly
      table_data_temp_dedups = defaultdict(lambda: [None, None, [], [], []])
      for cnt, data_id, nomdiff, pred_lmx, gt_lmx in table_data_temp:
        table_data_temp_dedups[data_id][0] = cnt
        table_data_temp_dedups[data_id][1] = data_id
        table_data_temp_dedups[data_id][2].append(nomdiff) 
        table_data_temp_dedups[data_id][3].append(pred_lmx)
        table_data_temp_dedups[data_id][4].append(gt_lmx)
      
      table_data_temp = list(table_data_temp_dedups.values())
      del table_data_temp_dedups
      
      # re-calc nomdiff_mean
      nomdiff_sum = 0
      for _, _, nomdiff, *_ in table_data_temp:
        nomdiff_sum += max(nomdiff)
      
      nomdiff_mean = nomdiff_sum / len(table_data_temp)
    
    # save omr_ned summary log
    log_path = valid_inference_dir / f'omr_ned_summary.txt'
    with open(log_path, 'w') as log_file:
      print(f"Evaluation results: Validation:{iter_cnt}", file=log_file)
      print(f"OMR-NED Macro Avg: {metrics.macro_average_omr_ned:.4f}", file=log_file)
      print(f"OMR-NED Micro Avg: {metrics.micro_average_omr_ned:.4f}", file=log_file)
      print(f"Total Successful Samples: {metrics.total_num_success}", file=log_file)
      print(f"Mean Difference of Number of Measures : {nomdiff_mean}", file=log_file)
      print(f"Detailed results saved to: {metrics.output_file_path}", file=log_file)
    
    
    # log inferenced lmx and metrics
    with open(metrics.output_file_path, 'r', encoding='utf-8') as f:
      reader = csv.reader(f, delimiter='\t')
      header = next(reader)
      rows = list(reader)[:num_inference_log]
    
    for idx, ((inter_cnt, data_id, nomdiff, pred_lmx, gt_lmx), row) in enumerate(zip(table_data_temp, rows)):
      omr_ned = row[5]
      
      if level == 'partwise':
        nomdiff = ','.join([ str(n) for n in nomdiff ])
        
        if encoding == 'lmxe':
          pred_lmx = '\n'.join(
            LMXEFile.load(Path(row[3])).measures
          )
          gt_lmx = '\n'.join(
            LMXEFile.load(Path(row[2])).measures
          )
        
        elif encoding == 'krn':
          pred_path = Path(row[3])
          if pred_path.exists():
            pred_lmx = pred_path.read_text()
          else:
            pred_paths = pred_path.parent.glob(f"{pred_path.stem}*.krn")
            pred_paths = sorted(pred_paths)
            pred_lmx = '\n\n'.join(
              Path(p).read_text()
              for p in pred_paths
            )
          
          gt_path = Path(row[2])
          if gt_path.exists():
            gt_lmx = gt_path.read_text()
          else:
            gt_paths = gt_path.parent.glob(f"{gt_path.stem}*.krn")
            gt_paths = sorted(gt_paths)
            gt_lmx = '\n\n'.join(
              Path(p).read_text() 
              for p in gt_paths
            )
      
      
      # render image from decoded outputs
      pred_path = Path(row[3])
      
      pred_img = self._render_score_from_inferenced_outputs(
        pred_path, 
        encoding, 
        inter_cnt, 
        data_id
      )
      
      if pred_img is not None:
        gt_img = log_dict['input_image'][idx].image # PIL image
        gt_img = gt_img.convert('RGB') # <Gray|RGB|RGBA> -> <RGB>
        gt_img = np.array(gt_img)
        concat_img = concat_images_vertically(
          images=(gt_img, pred_img),
          margin=10,
          config=self.config,
        )
        
      else: # if error occurs during rendering, log a blank image instead
        concat_img = np.zeros((10,10,3), dtype=np.uint8)
      
      cv2.imwrite(pred_path.with_suffix('.png'), concat_img)
      
      log_dict['pred_image'].append(
        wandb.Image(
          concat_img,
          caption=f"{data_id}"
        )
      )
      
      if inferenced_lmx_table:
        inferenced_lmx_table.add_data(
          inter_cnt,
          data_id,
          omr_ned,
          nomdiff,
          pred_lmx,
          gt_lmx
        )
    
    if self.log:
      self.wandb_run.log(
        {
          'valid.inf.omr_ned_macro': metrics.macro_average_omr_ned,
          'valid.inf.omr_ned_micro': metrics.micro_average_omr_ned,
          'valid.inf.no_success': metrics.total_num_success,
          'valid.inf.nomdiff': nomdiff_mean,
        }, 
        step=iter_cnt
      )

      self.wandb_run.log(log_dict, step=iter_cnt)

      if inferenced_lmx_table:
        self.wandb_run.log({"inferenced_lmx": inferenced_lmx_table})
        self.infer_table = inferenced_lmx_table
      
      print(f"Inference: {iter_cnt}th iter: Log: Done")