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
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
from tqdm import tqdm
from pathlib import Path
from pytorch_lightning.utilities import rank_zero_info
from pathlib import Path
def _extract_group_from_path(p: str) -> str:
    if not isinstance(p, str):
        return "unknown"
    pl = p.lower()
    if "nondiseased-biased" in pl:
        return "Nondiseased-biased"
    if "nondiseased-nonbiased" in pl or "nonbiased" in pl or "non-biased" in pl:
        return "Nondiseased-nonbiased"
    return "unknown"

@torch.no_grad()
def compute_test_entropy_summary(model, datamodule, device):
    """
    Returns:
      summary: dict with mean entropies per group and overall
      per_item: list of dicts with {'file_stem','group','entropy'}
    """
    test_loader = datamodule.test_dataloader()
    if test_loader is None:
        return None, []

    model.eval()
    model.to(device)

    per_item = []
    all_entropies = []
    by_group = {"Nondiseased-biased": [], "Nondiseased-nonbiased": [], "unknown": []}

    for batch in test_loader:
        inputs = batch["data"].to(device, non_blocking=True)
        # Expect model to return (probs, logits) when return_logits=True
        preds, logits = model(inputs, return_logits=True)

        # logits: (B, C, D, H, W). Compute softmax + voxelwise entropy.
        probs = torch.softmax(logits, dim=1)
        entropy_vox = -(probs * (probs + 1e-10).log()).sum(dim=1)       # (B, D, H, W)
        entropy_mean = entropy_vox.flatten(1).mean(dim=1).cpu().numpy() # (B,)

        # Resolve identifiers
        stems = batch.get("file_stem", [None] * len(entropy_mean))
        paths = batch.get("path", stems)

        for i, e in enumerate(entropy_mean):
            fp = paths[i] if isinstance(paths, (list, tuple)) else paths
            stem = stems[i] if isinstance(stems, (list, tuple)) else stems
            g = _extract_group_from_path(fp if isinstance(fp, str) else (stem or ""))
            by_group.setdefault(g, []).append(float(e))
            all_entropies.append(float(e))
            per_item.append({
                "file_stem": stem if isinstance(stem, str) else str(stem),
                "group": g,
                "entropy": float(e)
            })

    def _mean(x):
        return float(np.mean(x)) if len(x) else 0.0

    summary = {
        "count_all": len(all_entropies),
        "mean_entropy_all": _mean(all_entropies),
        "count_biased": len(by_group.get("Nondiseased-biased", [])),
        "mean_entropy_biased": _mean(by_group.get("Nondiseased-biased", [])),
        "count_nonbiased": len(by_group.get("Nondiseased-nonbiased", [])),
        "mean_entropy_nonbiased": _mean(by_group.get("Nondiseased-nonbiased", [])),
    }
    return summary, per_item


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


    import torch.nn as nn
    n_drop = sum(1 for m in model.model.modules() if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)))
    print("[main] Num dropout layers in UNet:", n_drop)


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
    min_delta=0.01,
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
    torch.cuda.empty_cache()
    print("train files:", len(dm_3d.train_dataset))
    print("train batches per epoch:", len(dm_3d.train_dataloader()))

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


        # --- NEW: compute & save test-set entropies (grouped + overall) ---
        cycle_dir = os.path.join(checkpoint_path, f'{len(train_file_paths)}labeled')
        os.makedirs(cycle_dir, exist_ok=True)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ent_summary, ent_items = compute_test_entropy_summary(best_model, dm_3d, device=device)

        if ent_summary is not None:
            # include cycle tag and timestamp
            ent_summary_out = {
                "cycle": f"{len(train_file_paths)}labeled",
                "timestamp": datetime.now().isoformat(timespec='seconds'),
                **ent_summary
            }
            # Save ONE summary file per cycle
            with open(os.path.join(cycle_dir, "test_entropy_summary.json"), "w") as f:
                json.dump(ent_summary_out, f, indent=2)

            # (Optional but handy) also append to a global CSV across cycles
            try:
                import pandas as pd
                row = {
                    "cycle": ent_summary_out["cycle"],
                    "mean_entropy_biased": ent_summary_out["mean_entropy_biased"],
                    "mean_entropy_nonbiased": ent_summary_out["mean_entropy_nonbiased"],
                    "mean_entropy_all": ent_summary_out["mean_entropy_all"],
                    "count_biased": ent_summary_out["count_biased"],
                    "count_nonbiased": ent_summary_out["count_nonbiased"],
                    "count_all": ent_summary_out["count_all"],
                }
                csv_path = os.path.join(checkpoint_path, "test_entropy_over_cycles.csv")
                df = pd.DataFrame([row])
                os.makedirs(os.path.dirname(csv_path), exist_ok=True)
                df.to_csv(csv_path, mode='a', index=False, header=not os.path.exists(csv_path))
            except Exception as e:
                print("[warn] Could not append test entropy to CSV:", e)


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
    elif strategy == 'Entropy'  or strategy == 'WEntropy_dice_train' or strategy == 'WEntropy_dice_test' or strategy == 'WEntropy-entropy' or strategy == 'Entropy2'  or strategy == 'WEntropy_dice_train2' or strategy == 'WEntropy_dice_test2' or strategy == 'WEntropy-entropy2':
        kwargs['labeled_dataloader'] = datamodule.labeled_dataloader()
        kwargs['test_dataloader']    = datamodule.test_dataloader()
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
        

        #After sampling call, save both z-scores and selected file names for Entropy and WEntropy-entropy strategies
        if sampling_config['strategy'] in ['Entropy', 'Entropy_scaled', 'WEntropy_dice_train_scaled',]:
            cycle_id = f"{len(train_config['loaders']['train']['file_paths'])}labeled"
            z_rows = [
                {"cycle": cycle_id, "type": "z_score", "group": g, "z_score": z, "weight": sampler.group_weights[g]}
                for g, z in sampler.group_z_scores.items()
            ]
            selected_file_rows = [
                {"cycle": cycle_id, "type": "selected_file", "strategy": sampling_config['strategy'], "selected_file": file_path , "biased_entropy": sampler.biased_entropies, "nonbiased_entropy": sampler.nonbiased_entropies }
                for file_path in new_indices
            ]
            # NEW: Compute added and current (after add) counts
            added_biased = len([fp for fp in new_indices if _extract_group_from_path(fp) == "Nondiseased-biased"])
            added_nonbiased = len([fp for fp in new_indices if _extract_group_from_path(fp) == "Nondiseased-nonbiased"])
            added_unknown = len(new_indices) - added_biased - added_nonbiased

            current_biased = len([fp for fp in args.train__file_paths if _extract_group_from_path(fp) == "Nondiseased-biased"])
            current_nonbiased = len([fp for fp in args.train__file_paths if _extract_group_from_path(fp) == "Nondiseased-nonbiased"])
            current_unknown = len(args.train__file_paths) - current_biased - current_nonbiased

            after_biased = current_biased + added_biased
            after_nonbiased = current_nonbiased + added_nonbiased
            after_unknown = current_unknown + added_unknown

            added_counts_row = {
                "cycle": cycle_id,
                "type": "added_counts",
                "biased": added_biased,
                "nonbiased": added_nonbiased,
                "unknown": added_unknown
            }
            current_counts_row = {
                "cycle": cycle_id,
                "type": "current_counts",
                "biased": after_biased,
                "nonbiased": after_nonbiased,
                "unknown": after_unknown
            }

            all_rows = z_rows + selected_file_rows + [added_counts_row, current_counts_row]

            import pandas as pd, os
            zfile = os.path.join(checkpoint_path, 'z_scores_over_cycles.csv')
            os.makedirs(os.path.dirname(zfile), exist_ok=True)
            pd.DataFrame(all_rows).to_csv(zfile, mode='a', index=False, header=not os.path.exists(zfile))

            # Save train and sampling time
            time_dict = {
                'train time (min)': np.round(train_time/60, 2),
                'sampling time (min)': np.round(sampling_time/60, 2)
            }
            results_path = os.path.join(checkpoint_path, '{}labeled'.format(len(train_config["loaders"]["train"]["file_paths"])), 'time.json')
            with open(results_path, 'w') as file:
                json.dump(time_dict, file, indent=4, cls=NpEncoder)


        elif sampling_config['strategy'] == 'RS':
            cycle_id = f"{len(train_config['loaders']['train']['file_paths'])}labeled"

            selected_file_rows = [
                {"cycle": cycle_id, "type": "selected_file", "strategy": sampling_config['strategy'], "selected_file": file_path}
                for file_path in new_indices
            ]

            added_biased = len([fp for fp in new_indices if _extract_group_from_path(fp) == "Nondiseased-biased"])
            added_nonbiased = len([fp for fp in new_indices if _extract_group_from_path(fp) == "Nondiseased-nonbiased"])
            added_unknown = len(new_indices) - added_biased - added_nonbiased

            current_biased = len([fp for fp in args.train__file_paths if _extract_group_from_path(fp) == "Nondiseased-biased"])
            current_nonbiased = len([fp for fp in args.train__file_paths if _extract_group_from_path(fp) == "Nondiseased-nonbiased"])
            current_unknown = len(args.train__file_paths) - current_biased - current_nonbiased

            after_biased = current_biased + added_biased
            after_nonbiased = current_nonbiased + added_nonbiased
            after_unknown = current_unknown + added_unknown

            added_counts_row = {
                "cycle": cycle_id,
                "type": "added_counts",
                "biased": added_biased,
                "nonbiased": added_nonbiased,
                "unknown": added_unknown
            }
            current_counts_row = {
                "cycle": cycle_id,
                "type": "current_counts",
                "biased": after_biased,
                "nonbiased": after_nonbiased,
                "unknown": after_unknown
            }

            all_rows = selected_file_rows + [added_counts_row, current_counts_row]

            import pandas as pd, os
            zfile = os.path.join(checkpoint_path, 'z_scores_over_cycles.csv')
            os.makedirs(os.path.dirname(zfile), exist_ok=True)
            pd.DataFrame(all_rows).to_csv(zfile, mode='a', index=False, header=not os.path.exists(zfile))

            # Save train and sampling time
            time_dict = {
                'train time (min)': np.round(train_time/60, 2),
                'sampling time (min)': np.round(sampling_time/60, 2)
            }
            results_path = os.path.join(checkpoint_path, '{}labeled'.format(len(train_config["loaders"]["train"]["file_paths"])), 'time.json')
            with open(results_path, 'w') as file:
                json.dump(time_dict, file, indent=4, cls=NpEncoder)
        args.train__file_paths += new_indices
