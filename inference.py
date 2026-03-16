import sys
from pathlib import Path
import argparse
from typing import List, Union
from time import time
from datetime import datetime

import csv
import json
from omegaconf import OmegaConf, DictConfig
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader

from sqomr import data_utils
from sqomr.data_utils import OMRInferenceDataset, VOCAB_DICT
from sqomr.model_zoo import OMRModel
from sqomr.vocab_utils import LMXVocab

from sqomr.train_utils import load_config


get_ts = lambda: datetime.now().strftime('%Y-%m-%d-%H:%M:%S')


def get_dataset(data_path:str|Path):
  data_path = Path(data_path)

  if data_path.is_file() and ( data_path.suffix == '.tsv' ):
    with open(data_path, 'r') as f:
      reader = csv.reader(f, delimiter='\t')
      data = [row[0] for row in reader]
      data = data[1:]
      assert all( Path(p).exists() for p in data ), "All paths in the .csv/.tsv file must be existing image files"
  
  elif data_path.is_dir():
    data = list(data_path.rglob('*.png'))
    data = [p for p in data]
  
  else:
    raise ValueError(f"Invalid data path: {data_path}. Must be a .csv file or a directory containing images.")

  return OMRInferenceDataset(data_paths=data)


def get_vocab(config) -> LMXVocab:
  encoding = config.data.sequence.type
  variant = config.data.sequence.variant
  VocabClass = VOCAB_DICT.get(encoding, LMXVocab)
  vocab = VocabClass(
    vocab_txt_fn=config.data.metadata_dirname / f'{encoding}_{variant}-vocabulary.txt',
    variant=variant,
    num_special_tokens=config.data.sequence.num_special_tokens,
  )

  return vocab


def generate_data_loader(config, dataset, vocab) -> DataLoader:
  collate_fn = getattr(
    data_utils, 
    config.data.collator, 
    data_utils.ImageSequenceCollator
  )(
    sequence_pad_value=vocab.pad_idx, 
    img_pad_value=config.data.image.get('pad_value', 1),
    max_image_height=config.nn_params.encoder_params.cnn_stack.input_height,
  )
  
  batch_size = config.train_params.batch_size
  
  return DataLoader(
    dataset,
    batch_size=batch_size, 
    shuffle=False, 
    drop_last=False,
    collate_fn=collate_fn,
  )


def parse_checkpoint_arg(wandb_dir:Path, checkpoint:Union[str|int]='latest'): # => (Path, int)
  checkpoint_dir = wandb_dir / 'files' / 'checkpoints'
  glob_checkpoints = lambda ptr: checkpoint_dir.glob(ptr)

  if checkpoint == 'latest':
    # load latest checkpoint
    pt_path = glob_checkpoints('*.pt')
    pt_path = sorted(pt_path, key=lambda x:int(x.stem.split('_')[0].replace('iter', '')))
    pt_path = list(pt_path)[-1] # largest iteration
    checkpoint = int(pt_path.stem.split('_')[0].replace('iter', ''))
  
  elif 'best' in checkpoint:
    pt_path = checkpoint_dir / f'{checkpoint}.pt'
    if not pt_path.exists():
      pt_path = glob_checkpoints('*.pt')
      pt_path = sorted(pt_path, key=lambda x:float(x.stem.split('_')[1].replace('loss', '')))
      pt_path = list(pt_path)[0] # smallest loss
  
  else:
    checkpoint = int(checkpoint)
    pt_path = glob_checkpoints(f'iter{checkpoint}_loss*.pt')
    pt_path = list(pt_path)
    
    if len(pt_path) < 0 or len(pt_path) > 1:
      raise ValueError(f"Checkpoint iter{checkpoint} not found")
    
    pt_path = pt_path[0]
  
  return pt_path, checkpoint


def prepare_model(config, vocab, pt_path):
  nn_params = config.nn_params
  max_sequence_length = config.train_params.max_sequence_length
  
  # init model from config
  model = OMRModel(
    model_type=nn_params.model_type,
    model_params=nn_params,
    max_length=max_sequence_length,
    vocab=vocab,
  )
  
  # load pretrained model
  pt = torch.load(pt_path, map_location="cpu", weights_only=False)
  model.load_state_dict(pt["model"])
  
  return model


def set_device():
  if torch.cuda.is_available():
    print("CUDA is available, using GPU")
    return torch.device("cuda")

  return torch.device('cpu')


def inference(config, model, data_loader, vocab, device, beam_size=1):
  # inference
  outputs = []
  for batch in tqdm(data_loader):
    image, _, _, target, _ = batch
    image = image.to(device)
    
    output = model.inference(input_img=image, beam_size=beam_size)
    
    if isinstance(output, torch.Tensor):
      output = output.to(device="cpu", dtype=torch.long)
    
    if beam_size > 1:
      outputs.append((target, [output[0][0]])) # take the best beam
      continue
    
    outputs.append((target, output))
  
  # postprocess
  GT_list = []
  pred_list = []
  for GT_t, pred_t in outputs:
    for GT, pred in zip(GT_t, pred_t):
      GT = vocab.decode(GT)
      pred = vocab.decode(pred)
      
      GT_list.append(GT)
      pred_list.append(pred)

  return GT_list, pred_list



def get_argument_parser():
  parser = argparse.ArgumentParser()
  parser.add_argument(
    "-w",
    "--experiment",
    required=True,
    type=str,
    help="wandb experiment path",
  )
  parser.add_argument(
    "-d",
    "--data-path",
    required=True,
    type=str,
    help="abolute path to the .csv file with image paths or directory containing images",
  )
  parser.add_argument(
    "--checkpoint",
    required=False,
    type=str,
    default='latest',
    help="select checkpoint, 'latest', 'best', or iteration number",
  )
  parser.add_argument(
    "--max-length",
    required=False,
    type=int,
    default=700,
    help="max length of the inference sequence",
  )
  parser.add_argument(
    "--beam-size",
    required=False,
    type=int,
    default=1,
    help="beam size for beam search decoding (default: 1, greedy decoding)",
  )
  
  return parser


def main():
  device = set_device()
  
  parser = get_argument_parser()
  args = parser.parse_args()

  wandb_dir = Path(args.experiment)
  config = load_config(wandb_dir)
  
  if config.nn_params.decoder_params.name == 'ZeusRNNDecoder':
    config.train_params.max_length = args.max_length
  
  if args.beam_size > 1:
    config.train_params.batch_size = 1  # beam search only supports batch size 1 for now
  
  # load data
  print(f"Loading images from {args.data_path} dataset")
  dataset = get_dataset(args.data_path)

  vocab = getattr(dataset, 'vocab', None)
  if vocab is None:
    vocab = get_vocab(config)
  
  
  if isinstance(dataset, OnTheFlyZeusScoreDataset):
    img_paths = dataset.data_paths
    lmx_paths, xml_paths = None, None

  else:
    img_paths, lmx_paths = list(zip(*dataset.data_path))
    xml_paths = [ Path(p).with_suffix('.musicxml') for p in lmx_paths ]
  
  data_loader = generate_data_loader(config, dataset, vocab)
  
  
  # load model from checkpoint
  pt_path, iter_cnt = parse_checkpoint_arg(wandb_dir, args.checkpoint)
  model = prepare_model(config, vocab, pt_path)
  if isinstance(iter_cnt, str):
    print(f"Loaded {iter_cnt} model checkpoint")
  else:
    print(f"Loaded model checkpoint from iteration {iter_cnt}")
  
  model.eval()
  model.to(device)


  # create output directory if not exists
  data_path = Path(args.data_path)
  if data_path.is_file():
    output_dir = data_path.parent / 'inference_output'
  else:
    output_dir = data_path / 'inference_output'
  
  output_dir.mkdir(parents=False, exist_ok=True)
  
  _, outputs = inference(config, model, data_loader, vocab, device, beam_size=args.beam_size)

  checkpoint_tag = iter_cnt if isinstance(iter_cnt, str) else f'iter{iter_cnt}'
  inference_output_path = output_dir / f'inference_{wandb_dir.stem}_{checkpoint_tag}.csv'

  print('saving LMX...')
  with open(inference_output_path, 'w') as f:
    writer = csv.writer(f)
    writer.writerow(['Image Path', 'LMX'])
    writer.writerows(list(zip(img_paths, outputs)))


if __name__ == "__main__":
  main()