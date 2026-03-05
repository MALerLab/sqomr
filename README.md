# Comparative Study on Optical Music Recognition of String Quartet Scores

This is the official code repository for the following Paper:
> **WIP OMR PAPER**
> https://do.not.exist/woring-on-progress-paper

This repository contains:
1. Training and inference scripts for the the following models:
    * PyTorch implementation of the [Zeus model](https://github.com/ufal/olimpic-icdar24)
    * Custom implementation of the [Sheet Music Transformer (SMT)](https://github.com/antoniorv6/SMT)
1. PyTorch implementation of image augmentation methods proposed in the [Mayer et al. (2024)](https://link.springer.com/chapter/10.1007/978-3-031-70552-6_4)

This repository does not contains:
1. Training and Test datasets. The final datasets can be downloaded from the [Releases page]() of this repository.
1. Preprocessing scripts for the datasets. For your reference, the preprocessing scripts are available in the [MALerLab/omr-data-preprocessor](https://github.com/MALerLab/omr-data-preprocessor)

If you want to tinker with or build upon this code, please checkout the [License](#licenses) and [Acknowledgement](#acknowledgement) sections for in-depth information.

## Project structure
```
    - sqomr/
        - config/
            - data/
                - <data config>.yaml
            - nn_params/
                - decoder_params/
                    - <decoder config>.yaml
                - encoder_params/
                    - <encoder config>.yaml
                - <nn config>.yaml
            - config.yaml
        - sqomr/ # Main codes are in here
            - nn/ # neural network related codes
                - decoders.py
                - encoders.py
                - layers.py # nn layers
                - utils.py
            - attention_utils.py # hook for attention visualization
            - data_utils.py # dataset classes and dataset maker classes
            - image_utils.py # image augmentation util functions
            - loss_utils.py # loss functions
            - model_zoo.py
            - render_utils.py # score rendering utilities
            - sampling_utils.py # sampling utilities for inference
            - train_utils.py # training utilities
            - trainer.py # trainer classes
            - vocab_utils.py # vocabulary classes
        - modules/ # external modules managed by git submodules
        - metadata/ # contains split, preprocess variations
            - <dataset name>/
                - train-segments.csv
                - valid-segments.csv
                - test-segments.csv
                - <encoding>-vocabulary.txt
        - notebooks/ # .ipynb files for analysis and visualization (TRACKED)
        - notebooks_local/ # personal .ipynb files (NOT TRACKED)
        - outputs/ # hydra stuffs, mainly not used (NOT TRACKED)
        - wandb/ # (NOT TRACKED)
            - <run id>/ # see train.generate_experiment_name for run_id 
                - checkpoints/
                    - <model ckpt>.pt
            - valid_out/
            - inferenced_outputs/
            - debug/
                - <debug runs>/
        - train.py
        - eval.py
        - inference.py
        - pyproject.toml # for dependency management
        - uv.lock # for dependency management
```


## Datasets

The final datasets can be downloaded from the [Releases page](https://github.com/ufal/olimpic-icdar24/releases) of the original code repository.  
For the in-depth information about the Dataset, please visit the original code repository.

## Licenses

Datasets are available under CC BY-SA license.

- OLiMPiC synthetic
- OLiMPiC scanned
- GrandStaff-LMX (only the added `.lmx` and `.musicxml` files)

The trained Zeus model is available under CC BY-SA license (available for download in the releases page).

Source code in this repository is available under the MIT license.


## Acknowledgement

If you publish material based on the LMX linearizer or the LMX data, we request you to include a reference to paper \[1\]. If you use the OLiMPiC dataset, you should also include a reference to the OpenScore Lieder corpus \[2\]. If you use the GrandStaff-LMX dataset, you should include a reference to the GradStaff dataset \[3\].


## References

\[1\] Jiří Mayer, Milan Straka, Jan Hajič jr., Pavel Pecina. Practical End-to-End Optical Music Recognition for Pianoform Music. *18th International Conference on Document Analysis and Recognition, ICDAR 2024.* Athens, Greece, August 30 - September 4, pp. 55-73, 2024.<br>
**DOI:** https://doi.org/10.1007/978-3-031-70552-6_4<br>
**GitHub:** https://github.com/ufal/olimpic-icdar24

\[2\] Mark Gotham, Robert Haigh, Petr Jonas. The OpenScore Lieder Corpus. *Music Encoding Conference.* Online, July 19-22, pp. 131-136, 2022.<br>
**DOI:** https://doi.org/10.17613/1my2-dm23<br>
**GitHub:** https://github.com/OpenScore/Lieder

\[3\] Antonio Ríos-Villa, David Rizo, José M. Iñesta, Jorge Calvo-Zaragoza. End-to-end optical music recognition for pianoform sheet music. *International Journal on Document Analysis and Recognition, IJDAR* vol. **26**, pp. 347-362, (2023)<br>
**DOI:** https://doi.org/10.1007/s10032-023-00432-z<br>
**GitHub:** https://github.com/multiscore/e2e-pianoform