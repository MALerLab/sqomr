import torch
from lsomr.zeus_nn import ZeusEyeball

# pt_pak = torch.load('checkpoints/grandol_uniqv_4:1_icml/checkpoints/eyeball.pt')
pt_pak = torch.load('checkpoints/grandol_uniqv_4:1_yolo_resized/checkpoints/eyeball.pt', map_location='cpu', weights_only=False)

config = pt_pak['config']
eyeball = ZeusEyeball(
  config['dim'],
  config['cnn_ch'],
  config['cnn_stages'],
  config['cnn_resblocks'],
  conv_layer_name=config['conv_layer_name'],
)

eyeball.load_state_dict(pt_pak['model'])


eyeball(torch.rand(16, 1, 192, 416)) 