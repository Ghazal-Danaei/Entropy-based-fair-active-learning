# <center>Entropy-based Fair Active Learning </center>

This is the code associated with the paper [*Exploring Entropy-based Active Learning for Fair Brain Segmentation*](https://openreview.net/pdf?id=yy1z0ut7ge) by Ghazal Danaee, Melanie Gaillochet, Christian Desrosiers, Herve Lombaert, and Sylvain Bouix <br/> <br/>


## Setup
Create a virtual environments and install the packages of `requirements.txt`:
```
$ virtualenv venv
$ source venv/bin/activate
$ pip install -r requirements.txt
```

## Data
We assume the data folder (`data_dir`) has the following structure:
T1-w Images and labels should be in .hdf5 format.
```
data
├── <dataset_name> 
│ └── preprocessed
│   └── train
|       └── data.hdf5
|       └── label.hdf5
|
|      
│   └── test
|       └── data.hdf5
|       └── label.hdf5

```


## Code

### Bash script
### Running an Experiment

Use the following command to launch an active learning experiment:

CUDA_VISIBLE_DEVICES=<gpu_id> Bash_scripts/bash_AL_NAc6_syn_new.sh <data_dir> <output_dir> <exp_id> <train_config> <sampling_config> <seed>
Parameters:
- <gpu_id>: GPU index to use
- data_dir>: path to the dataset directory
- <output_dir>: directory where experiment outputs will be saved
- <exp_id>: experiment name or identifier
- <train_config>: path to the training configuration file
- <sampling_config>: path to the sampling configuration file
- <seed>: random seed for reproducibility
## Example:

```
$ CUDA_VISIBLE_DEVICES=1 Bash_scripts/bash_AL_NAc6_syn_new.sh \
  /home/at84490/Documents/projects/Active-learning-project/StochasticBatchAL-main2-scheduler/data \
  /home/at84490/Documents/projects/Active-learning-project/StochasticBatchAL-main2-scheduler/experiment_1 \
  1 \
  /home/at84490/Documents/projects/Active-learning-project/StochasticBatchAL-main2-scheduler/src/Configs/train_config_syn_1.yaml \
  /home/at84490/Documents/projects/Active-learning-project/StochasticBatchAL-main2-scheduler/src/Configs/sampling_config/Entropy_Wdice_train_scaled.yaml \
  33
```
## Description

This command runs main.py through the script bash_AL_NAc6_syn_new.sh. It uses GPU 1, loads the dataset from the specified data directory, saves results to the output directory, assigns experiment ID 1, uses the training configuration train_config_syn_1.yaml, applies the sampling strategy defined in Entropy_Wdice_train_scaled.yaml, and sets the random seed to 33.

## Notes
CUDA_VISIBLE_DEVICES specifies which GPU is visible to the script.
The bash script forwards the input arguments to main.py.
The initial labeled volumes are predefined inside the bash script.
The output directory stores experiment logs, checkpoints, and results.