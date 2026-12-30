from pathlib import Path

import csv
import re
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader

from sqomr import datasets
from sqomr.utils.train import prepare_model
from sqomr.utils.vocab import VOCAB_DICT, LMXVocab
from sqomr.utils import data as data_utils


def set_device():
  if torch.cuda.is_available():
    print("CUDA is available, using GPU")
    return torch.device("cuda")

  return torch.device('cpu')


def get_dataset(data_path:str|Path):
  data_path = Path(data_path)

  if data_path.is_file() and ( data_path.suffix == '.tsv' ):
    with open(data_path, 'r') as f:
      reader = csv.reader(f, delimiter='\t')
      header = next(reader)
      data = [row[0] for row in reader]
      assert all( Path(p).exists() for p in data ), "All paths in the .csv/.tsv file must be existing image files"
  
  elif data_path.is_dir():
    data = data_path.rglob('*.png')
    data = sorted(data)
  
  else:
    raise ValueError(f"Invalid data path: {data_path}. Must be a .csv file or a directory containing images.")

  return datasets.OMRInferenceDataset(data_path_list=data)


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


def get_vocab(config):
  encoding = config.data.sequence.type
  variant = config.data.sequence.variant
  VocabClass = VOCAB_DICT.get(encoding, LMXVocab)
  vocab = VocabClass(
    vocab_fn=config.data.metadata_dirname / f'{encoding}_{variant}-vocabulary.txt',
    num_special_tokens=config.data.sequence.num_special_tokens,
    variant=variant,
  )

  return vocab


def load_model(config, vocab, pt_path):
  # init model from config
  model = prepare_model(config, vocab)
  
  # load pretrained model
  pt = torch.load(pt_path, map_location="cpu", weights_only=False)
  model.load_state_dict(pt["model"])
  
  return model


def parse_checkpoint_arg(
  wandb_dir:Path, 
  checkpoint:str|int='latest',
  best_model_metric:str='omr_ned'
) -> tuple[Path,int|str]:
  checkpoint_dir = wandb_dir / 'files' / 'checkpoints'
  glob_checkpoints = lambda ptr: checkpoint_dir.glob(ptr)
  
  def iteration_checkpoints():
    for path in glob_checkpoints('iter*.pt'):
      match = re.fullmatch(r'iter([0-9]+)(?:_.+)?', path.stem)
      if match and path.is_file():
        yield int(match.group(1)), path

  if checkpoint == 'last':
    pt_path = checkpoint_dir / 'last.pt'
    if pt_path.is_file():
      return pt_path, checkpoint
    checkpoint = 'latest' # fallback to 'latest' if 'last' checkpoint not found

  if checkpoint == 'latest':
    # Only numbered checkpoints represent iterations; best.pt and last.pt
    # are aliases written by the trainer, not iteration numbers.
    candidates = list(iteration_checkpoints())
    if not candidates:
      raise ValueError(f"No iteration checkpoints found in {checkpoint_dir}")
    checkpoint, pt_path = max(candidates, key=lambda item: (item[0], item[1].name))

  elif checkpoint == 'best':
    pt_path = checkpoint_dir / f'{checkpoint}.pt'
    
    if not pt_path.exists():
      pt_path = glob_checkpoints('*.pt')
      
      def extract_metric_from_filename(p_p, metric_name=best_model_metric):
        try:
          metric_values = p_p.stem.split('_')[1:]
          metric_part_idx = {
            'validation_loss': 0,
            'validation_acc': 1,
            'omr_ned': 2,
          }.get(metric_name, 0) # default to validation_loss
          if metric_part_idx < len(metric_values):
            metric_value = metric_values[metric_part_idx]
            metric_value = metric_value.replace(metric_name, '')
            return float(metric_value)
          else:
            return float('inf') # assign worst possible metric value if the expected metric part is missing
          
        except Exception as e:
          print(f"Error extracting metric from filename {p_p.name}: {e}")
          return float('inf') # assign worst possible metric value if extraction fails
      
      pt_path = sorted(
        pt_path, 
        key=extract_metric_from_filename,
        reverse=(best_model_metric.endswith('acc'))
      )
      pt_path = list(pt_path)[0]
  
  else:
    checkpoint = int(checkpoint)
    pt_paths = [path for iteration, path in iteration_checkpoints()
                if iteration == checkpoint]
    if not pt_paths:
      raise ValueError(f"Checkpoint iter{checkpoint} not found")
    if len(pt_paths) > 1:
      raise ValueError(f"Multiple checkpoints found for iter{checkpoint}")
    pt_path = pt_paths[0]

  return pt_path, checkpoint


def inference(
  *,
  model, 
  data_loader, 
  vocab, 
  device, 
  beam_size=1
):
  outputs = []
  for batch in tqdm(data_loader, dynamic_ncols=True):
    image, _, _, target, _ = batch
    image = image.to(device)
    
    output = model.inference(
      input_img=image, 
      beam_size=beam_size
    )
    
    if isinstance(output, torch.Tensor):
      output = output.to("cpu")
    
    if beam_size > 1:
      outputs.append((target, [output[0][0]])) # take the best beam
      continue
    
    outputs.append((target, output))
  
  GT_list = []
  pred_list = []
  for GT_t, pred_t in tqdm(outputs, desc="Decoding Predictions", dynamic_ncols=True):
    for GT, pred in zip(GT_t, pred_t):
      GT = vocab.decode(GT)
      pred = vocab.decode(pred)
      
      GT_list.append(GT)
      pred_list.append(pred)

  return GT_list, pred_list