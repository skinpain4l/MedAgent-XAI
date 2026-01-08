---
dataset_info:
  features:
  - name: image
    dtype: image
  - name: labels
    sequence:
      class_label:
        names:
          '0': No Finding
          '1': Atelectasis
          '2': Cardiomegaly
          '3': Effusion
          '4': Infiltration
          '5': Mass
          '6': Nodule
          '7': Pneumonia
          '8': Pneumothorax
          '9': Consolidation
          '10': Edema
          '11': Emphysema
          '12': Fibrosis
          '13': Pleural_Thickening
          '14': Hernia
  splits:
  - name: train
    num_bytes: 1747683387.8691418
    num_examples: 4326
  - name: validation
    num_bytes: 698911757.0535402
    num_examples: 1730
  - name: test
    num_bytes: 512569776.5117862
    num_examples: 1279
  download_size: 2956482696
  dataset_size: 2959164921.4344683
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
  - split: validation
    path: data/validation-*
  - split: test
    path: data/test-*
---
