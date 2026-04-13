# transformer-scratch
Create simple Transformer block from scratch for sequence classification task

### Requirement
- torch==2.10.0
- numpy==2.0.2
- pandas==2.2.2

### Training model
Training model using YAML config to identify paths and model parameters as the example. Following command for train model:

```
python train.py --config_path CONFIG_PATH
```

### Visualization learning curve
After training 4 models using different model parameters, learning curve can be visualized using this following command (with folder path of each model and output path).

```
python visualize_lrcurve.py --path_model_a PATH1 --path_model_b PATH2 --path_model_c PATH3 --path_model_d PATH4 --path_output PATH_OUTPUT
```
