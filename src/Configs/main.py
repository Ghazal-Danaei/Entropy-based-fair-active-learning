import asyncio
import platform
from comet_ml import Experiment
import torch
import random
import os
from datetime import datetime
import numpy as np
import json
import time
from argparse import ArgumentParser
import warnings
from typing import Union, List
import numpy.core.multiarray
import torch, torch.serialization      # import torch first
torch.serialization._storage_weights_only_default = False
import pytorch_lightning as pl
from pytorch_lightning import seed_everything
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from pytorch_lightning.loggers import CometLogger

from Data.datamodule import MyDataModule
from Data.dataset import MyDataset
from Models.UNet import UNet
from Models.UNet_LearningLoss import UNetLearningLoss
from Utils.load_utils import get_dict_from_config, NpEncoder, save_to_logger
from Utils.utils import update_config_from_args
from Sampling.sampling import sample_new_indices
from Data.VolumeDataModule import VolumeDataModule
from Data.Volume3DDataset import Volume3DDataset
from Models.Lightning3DUNet import Lightning3DUNet
import h5py
import numpy as np
import torch
import os
from tqdm import tqdm
from pathlib import Path
from pytorch_lightning.utilities import rank_zero_info
from pathlib import Path


os.environ['PYTHONHASHSEED'] = str(42)  
torch.use_deterministic_algorithms(True, warn_only=True) 
torch.backends.cuda.matmul.allow_tf32 = False


def save_test_predictions(
    model,
    datamodule,
    output_dir,
    save_segmentation=False,
    compression="gzip"
):
    model.eval()
    model.freeze()

    test_loader = datamodule.test_dataloader()
    if test_loader is None:
        print("[save_test_predictions] No test dataloader. Skipping prediction saving.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[save_test_predictions] Saving predictions to {output_dir}")
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(test_loader, desc="Saving predictions")):
            inputs = batch["data"].to(device, non_blocking=True)
            preds, logits = model(inputs, return_logits=True)
            preds_np = preds.cpu().numpy()
            file_stems = batch["file_stem"]

            if save_segmentation:
                if preds_np.shape[1] > 1:
                    seg = np.argmax(preds_np, axis=1).astype(np.uint16)
                else:
                    seg = (preds_np > 0.5).astype(np.uint16).squeeze(1)
                to_save = seg
            else:
                to_save = preds_np

            for i in range(to_save.shape[0]):
                stem = file_stems[i]
                out_filename = f"{stem}_prediction.h5"
                out_path = output_dir / out_filename

                data_to_save = to_save[i]
                with h5py.File(out_path, "w") as f:
                    f.create_dataset("predictions", data=data_to_save, compression=compression)

    print("[save_test_predictions] Done saving predictions.")

def train_model(model_config, train_config, data_config, data_dir, logger_config,
                checkpoint_path=None, gpu_devices=1, seed=42):
    
    pl.seed_everything(seed, workers=True)
    os.environ["PL_GLOBAL_SEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True  # Ensure deterministic CuDNN
    torch.backends.cudnn.benchmark = False


    train_file_paths = train_config["loaders"]["train"]["file_paths"]
    val_file_paths   = train_config["loaders"]["val"]["file_paths"]
    test_file_paths = model_config["loaders"]["test"]["file_paths"]
    unlabeled_files = [f for f in data_config["train_volumes"] if f not in train_file_paths]
    print(f"Number of training files: {len(train_file_paths)}, unlabeled files: {len(unlabeled_files)}")
    print("train_file_paths:", train_file_paths)
    print("unlabeled_files:", unlabeled_files)

    dm_3d = VolumeDataModule(
        train_files=train_file_paths,
        val_files=val_file_paths,
        test_files=test_file_paths,
        unlabeled_files=unlabeled_files,
        batch_size=train_config["batch_size"],
        num_workers=train_config["num_workers"],
        raw_key=train_config["loaders"]["raw_internal_path"],
        label_key=train_config["loaders"]["label_internal_path"],
        seed =seed
    )
    dm_3d.setup("fit")

    model = Lightning3DUNet(
        model_config=train_config,
        optimizer_config=train_config["optimizer"],
        loss_config=train_config["loss"]["name"],
        lr=train_config["lr"],
        weight_decay=train_config["weight_decay"],
        sched_config=train_config.get("lr_scheduler", None),
        seed=seed
    )

    if logger_config['name'] == 'comet':
        logger = CometLogger(
            api_key=logger_config['api_key'],
            workspace=logger_config['workspace'],
            project_name=logger_config['project_name'],
            experiment_name=logger_config['experiment_name'],
        )
    else:
        logger = True

    checkpoint_cb = ModelCheckpoint(
        dirpath=os.path.join(checkpoint_path, '{}labeled'.format(len(train_file_paths))),
        monitor='val/dice',
        mode='max',
        save_top_k=1,
        save_last=True
    )
    lr_monitor = LearningRateMonitor(logging_interval='epoch')


    early_stop_callback = EarlyStopping(
    monitor='val/dice',
    min_delta=0.001,
    patience=50,
    verbose=True,
    mode='max'
)

  
    trainer = pl.Trainer(
        max_epochs=train_config["num_epochs"],
        devices=gpu_devices,
        accelerator='gpu',
        precision=32,

        logger=logger,
        callbacks=[checkpoint_cb, lr_monitor, early_stop_callback]
    )
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False
   

    train_start = time.time()
    trainer.fit(model, dm_3d)
    train_time = time.time() - train_start

    if len(test_file_paths) > 0:
        dm_3d.test_files = test_file_paths
        dm_3d.setup("test")
        torch.serialization.add_safe_globals([numpy.core.multiarray.scalar])
        # Load the best model for testing
        best_path = checkpoint_cb.best_model_path
        best_model = Lightning3DUNet.load_from_checkpoint(best_path)

        # Evaluate on test set using the best model
        test_results = trainer.test(model=best_model, datamodule=dm_3d)

        # Save metrics
        metrics_path = os.path.join(
            checkpoint_path,
            f'{len(train_file_paths)}labeled',
            'metrics.json'
        )
        with open(metrics_path, 'w') as f:
            json.dump(test_results, f, indent=4)

        # Save predictions using the best model
        preds_output_dir = os.path.join(checkpoint_path, f'{len(train_file_paths)}labeled', 'test_predictions')
        save_test_predictions(
            model=best_model,
            datamodule=dm_3d,
            output_dir=preds_output_dir,
            save_segmentation=True
        )

    print("› Best model:", checkpoint_cb.best_model_path)
    print("› Last model:", checkpoint_cb.last_model_path)

    save_to_logger(trainer.logger, 'hyperparameter', round(train_time / 60, 2), 'train time (min)')

    # Return the best model path for use in the main loop
    return trainer, model, dm_3d, train_time, checkpoint_cb.best_model_path

def get_all_train_indices(data_dir, dataset_name, val_indices, type='train', seed=0):
    ds_train = Volume3DDataset(data_dir, dataset_name, seed=seed)
    _all_indices = np.arange(len(ds_train))
    all_indices = _all_indices.tolist()
    if isinstance(val_indices, list):
        val_indices = val_indices
    elif isinstance(val_indices, int):
        val_indices = np.random.choices(all_indices, size=val_indices, replace=False)
    all_train_indices = np.setdiff1d(all_indices, val_indices)
    return all_train_indices

def get_kwargs_sampling(sampling_config, data_dir, data_config, datamodule, seed, device):
    strategy = sampling_config['strategy']
    sampling_params = sampling_config['sampling_params']
    kwargs = {}
    kwargs['seed'] = seed
    kwargs['device'] = device
    all_train_indices = get_all_train_indices(data_dir, data_config["dataset_name"], data_config["val_volumes"], type='train', seed=seed)
    if strategy == 'RS':
        pass
    elif strategy == 'Coreset':
        kwargs['labeled_dataloader'] = datamodule.labeled_dataloader()
    elif strategy == 'Entropy' or strategy == 'WEntropy-dice' or strategy == 'WEntropy-entropy':
        kwargs['labeled_dataloader'] = datamodule.train_dataloader()
        kwargs['test_dataloader']    = datamodule.test_dataloader()
        # kwargs['alpha'] = sampling_params.get('alpha', 0.1)  # Default alpha if not specified
    elif strategy == 'Dropout':
        kwargs['num_inferences'] = sampling_params['num_inferences']
        kwargs['uncertainty_metric'] = sampling_params['uncertainty_metric']
        kwargs['alpha'] = sampling_params['alpha']
    elif strategy == 'TTA':
        kwargs['num_inferences'] = sampling_params['num_inferences']
        kwargs['uncertainty_metric'] = sampling_params['uncertainty_metric']
        kwargs['alpha'] = sampling_params['alpha']
        kwargs['transform_config'] = sampling_params['transform']
    elif strategy == 'LearningLoss':
        kwargs['num_subset_indices'] = sampling_params['num_subset_indices']
    return kwargs

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument('--data_dir', default='', type=str, help='Directory for pre-downloaded imagenet or cache for CIFAR10.')
    parser.add_argument('--output_dir', default='', type=str, help='Directory for output run')
    parser.add_argument('--exp_id', default='', type=int, help='experiment number')
    parser.add_argument('--data_config', type=str, default='data_config/data_config_hippocampus.yaml')
    parser.add_argument('--model_config', type=str, default='/home/ghazal/projects/ctb-sbouix/ghazal/Active-learning-project/StochasticBatchAL-main2-scheduler/src/Configs/model_config.yaml')
    parser.add_argument('--train_config', type=str, default='train_config.yaml')
    parser.add_argument('--sampling_config', type=str, default='sampling_config/RS.yaml')
    parser.add_argument('--logger_config', type=str, default='logger_config.yaml')
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--num_gpu', default=1, help='number of GPU devices to use')
    parser.add_argument('--gpu_idx', default=None, type=int, help='otherwise, gpu index, if we want to use a specific gpu')
    parser.add_argument('--model__out_channels', type=int, help='number of output channels')
    parser.add_argument('--train__file_paths', type=str, nargs='+', help='Initial labeled volumes (list of .h5 paths).')
    parser.add_argument('--train__loss__normalize_fct', type=str)
    parser.add_argument('--train__loss__n_classes', type=int)
    parser = pl.Trainer.add_argparse_args(parser)
    args = parser.parse_args()
    print("Initial args.train__file_paths:", args.train__file_paths)

    manual_seed = args.seed
    pl.seed_everything(manual_seed, workers=True)
    os.environ["PL_GLOBAL_SEED"] = str(manual_seed)
    random.seed(manual_seed)
    np.random.seed(manual_seed)
    torch.manual_seed(manual_seed)
    torch.cuda.manual_seed_all(manual_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    gpu_devices = [args.gpu_idx] if args.gpu_idx is not None else args.num_gpu
    print('gpu_devices {}'.format(gpu_devices))

    start_time = datetime.today()
    exp_id = args.exp_id
   # log_id = '{}_{}h{}min'.format(start_time.date(), start_time.hour, start_time.minute)
    print('args.train__file_paths {}'.format(args.train__file_paths))
    red_init_labels = str(args.train__file_paths).replace('[', '').replace(']', '').replace(',', '-').replace(' ', '')[:40]
    experiment_name = Path(args.sampling_config).stem
    checkpoint_path = os.path.join(args.output_dir, experiment_name+ str(exp_id) + '_seed{}'.format(args.seed))
    print('checkpoint_path: {}'.format(checkpoint_path))

    train_config = get_dict_from_config(args.train_config)
    sampling_config = get_dict_from_config(args.sampling_config)
    data_config = get_dict_from_config(args.data_config)
    if data_config["transform"] is None:
        data_config["transform"] = {}
    model_config = get_dict_from_config(args.model_config)
    logger_config = get_dict_from_config(args.logger_config)
    model_config = update_config_from_args(model_config, args, 'model', False)
    logger_config = update_config_from_args(logger_config, args, 'logger', False)
    logger_config['experiment_name'] = experiment_name
    manual_seed = args.seed

    

    initial_labeled_set = args.train__file_paths.copy()

    num_al_cycles = train_config["sampling"]["num_cycles"]
    for al_cycle in range(num_al_cycles):
        
        train_config = update_config_from_args(train_config, args, 'train', al_cycle)

        if args.train__file_paths is not None and al_cycle == 0:
            train_config["loaders"]["train"]["file_paths"] = args.train__file_paths
            print("Set initial train_file_paths:", train_config["loaders"]["train"]["file_paths"])

        # if train_config["transform"] is None:
            # train_config["transform"] = {}
        # print(train_config)

        print('\n ### al cycles {} with {} samples #### \n'.format(al_cycle, len(train_config["loaders"]["train"]["file_paths"])))

        # Train and get the best model path
        trainer, task_model, AL_data_module, train_time, best_model_path = train_model(
            model_config, train_config, data_config, args.data_dir, logger_config,
            checkpoint_path, gpu_devices, args.seed
        )

        # Load the best model
        best_model = Lightning3DUNet.load_from_checkpoint(best_model_path)

        # Log that we're using the best model
        print(f"Using best model from checkpoint: {best_model_path}")
        save_to_logger(trainer.logger, 'text', f"Using best model from checkpoint: {best_model_path}", 'model_used')

        # Save initial labeled set and setup
        save_to_logger(trainer.logger, 'hyperparameter', initial_labeled_set, 'initial_labeled_set')

        # Sample new indices using the best model
        kwargs = get_kwargs_sampling(sampling_config, args.data_dir, data_config, AL_data_module, args.seed, 'cuda:0')
        new_indices, sampling_time, sampler = sample_new_indices(
            sampling_config,
            budget=train_config["sampling"]["budget"],
            unlabeled_dataloader=AL_data_module.unlabeled_dataloader(),
            model=best_model,
            trainer=trainer,
            **kwargs
        )
        
        # After sampling call
        if sampling_config['strategy']== 'WEntropy-dice' or sampling_config['strategy'] == 'WEntropy-entropy':
            z_rows = [
                {"cycle": f"{len(train_config['loaders']['train']['file_paths'])}labeled", "group": g, "z_score": z, "weight": sampler.group_weights[g]}
                for g, z in sampler.group_z_scores.items()
            ]

            import pandas as pd, os
            zfile = os.path.join(checkpoint_path, 'z_scores_over_cycles.csv')
            pd.DataFrame(z_rows).to_csv(zfile, mode='a', index=False, header=not os.path.exists(zfile))

            # Save train and sampling time
            time_dict = {
                'train time (min)': np.round(train_time/60, 2),
                'sampling time (min)': np.round(sampling_time/60, 2)
            }
            results_path = os.path.join(checkpoint_path, '{}labeled'.format(len(train_config["loaders"]["train"]["file_paths"])), 'time.json')
            with open(results_path, 'w') as file:
                json.dump(time_dict, file, indent=4, cls=NpEncoder)

        args.train__file_paths += new_indices
