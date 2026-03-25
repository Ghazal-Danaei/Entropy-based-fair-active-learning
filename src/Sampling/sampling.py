import time
import numpy as np
import torch
from pytorch_lightning import seed_everything
from Utils.load_utils import save_to_logger

from Sampling.entropy_sampler_scaled import EntropySampler2
from Sampling.WEntropySampler_dice_train_scaled import WEntropySampler_dice_train2
from Sampling.entropy_sampler import EntropySampler
from Sampling.WEntropySampler_dice_train import WEntropySampler_dice_train
from Sampling.dropout_sampler import DropoutSampler
from Sampling.TTA_sampler import TTASampler
from Sampling.learningloss_sampler import LearningLossSampler
from Utils.stochasticbatches_utils import generate_random_groups, aggregate_group_uncertainty, select_top_positions_with_highest_uncertainty
def _extract_group(file_path):
    parts = file_path.split('/')
    for i, part in enumerate(parts):
        if part == 'preprocessed':
            return parts[i+1]
    return None

def sample_new_indices(sampling_config, budget, unlabeled_dataloader, model, trainer, **kwargs):
    """
    Implements the logic of sample selection for labeling (AL step).

    Args:
        sampling_config (dict): e.g. {'strategy': 'RS', 'sampling_params': {...}}
        budget (int): how many new samples (volumes/patches) to label
        unlabeled_dataloader (DataLoader): the DataLoader with unlabeled data
        model (Lightning3DUNet): the model to use for uncertainty computation
        trainer (pl.Trainer): the PL trainer for logging
        **kwargs: other parameters like 'seed', 'device', etc.

    Returns:
        (unlabeled_path_list, total_sampling_time): the newly chosen unlabeled file paths, plus total time in seconds
    """
    strategy = sampling_config['strategy']
    sampling_params = sampling_config['sampling_params']
    print('\n sampling strategy {}'.format(strategy))

    seed = kwargs.get('seed')
    device = kwargs.get('device', 'cuda:0')

    # Remove 'device' from kwargs to avoid duplicate argument
    kwargs_without_device = {k: v for k, v in kwargs.items() if k != 'device'}

    unlabeled_file_paths = unlabeled_dataloader.dataset.file_paths
    num_unlabeled = len(unlabeled_file_paths)
    print(f'Number of unlabeled volumes: {num_unlabeled}')

    position_list = list(range(num_unlabeled))
    save_to_logger(trainer.logger, 'hyperparameter', strategy, 'sampling_strategy')
    save_to_logger(trainer.logger, 'hyperparameter', sampling_params, 'sampling_config')

    seed_everything(seed)

    uncertainty_based_strategies = ['Entropy', 'Dropout', 'LearningLoss', 'TTA', "WEntropy_dice_train",
    'Entropy_scaled',  "WEntropy_dice_train_scaled"]
    
    additional_time = 0
    sampling_time = 0
    sampler = None
    if strategy == 'NRS':
        sampling_start_time = time.time()
        group_sampling = sampling_params.get('groups', None)
        if group_sampling:
            unlabeled_path_list = []
            for group, num_to_sample in group_sampling.items():
                group_files = [fp for fp in unlabeled_file_paths if get_group(fp) == group]
                if group_files:
                    sampled = np.random.choice(
                        group_files,
                        size=min(num_to_sample, len(group_files)),
                        replace=False
                    )
                    unlabeled_path_list.extend(sampled)
        else:
            query_positions = list(np.random.choice(
                position_list,
                size=min(budget, num_unlabeled),
                replace=False
            ))
            unlabeled_path_list = [unlabeled_file_paths[pos] for pos in query_positions]
        sampling_time = time.time() - sampling_start_time
        uncertainty_values = []

    elif strategy == 'RS':
        sampling_start_time = time.time()
        query_positions = list(np.random.choice(position_list, size=min(budget, num_unlabeled), replace=False))
        unlabeled_path_list = [unlabeled_file_paths[pos] for pos in query_positions]
        sampling_time = time.time() - sampling_start_time
        uncertainty_values = []

    elif strategy in uncertainty_based_strategies:
        if strategy == 'Entropy':
            kwargs_without_device['labeled_dataloader'] = kwargs.get('labeled_dataloader')
            kwargs_without_device['test_dataloader'] = kwargs.get('test_dataloader')
            sampler = EntropySampler(budget, model, device , **kwargs_without_device)
            unlabeled_path_list, uncertainty_list, sampling_time = sampler.get_uncertainty(unlabeled_dataloader)
        
        elif strategy == 'WEntropy_dice_train':
            kwargs_without_device['unlabeled_dataloader'] = unlabeled_dataloader
            kwargs_without_device['labeled_dataloader'] = kwargs.get('labeled_dataloader')
            kwargs_without_device['test_dataloader'] = kwargs.get('test_dataloader')
            sampler = WEntropySampler_dice_train(budget, model, device , **kwargs_without_device)
            unlabeled_path_list, uncertainty_list, sampling_time = sampler.get_uncertainty(unlabeled_dataloader)


        elif strategy == 'Entropy_scaled':
            kwargs_without_device['labeled_dataloader'] = kwargs.get('labeled_dataloader')
            kwargs_without_device['test_dataloader'] = kwargs.get('test_dataloader')
            sampler = EntropySampler2(budget, model, device , **kwargs_without_device)
            unlabeled_path_list, uncertainty_list, sampling_time = sampler.get_uncertainty(unlabeled_dataloader)
        
        elif strategy == 'WEntropy_dice_train_scaled':
            kwargs_without_device['unlabeled_dataloader'] = unlabeled_dataloader
            kwargs_without_device['labeled_dataloader'] = kwargs.get('labeled_dataloader')
            kwargs_without_device['test_dataloader'] = kwargs.get('test_dataloader')
            sampler = WEntropySampler_dice_train2(budget, model, device , **kwargs_without_device)
            unlabeled_path_list, uncertainty_list, sampling_time = sampler.get_uncertainty(unlabeled_dataloader)

        elif strategy == 'Dropout':
            sampler = DropoutSampler(budget, model, device, **kwargs_without_device)
            unlabeled_path_list, uncertainty_list, sampling_time = sampler.get_uncertainty(unlabeled_dataloader)
        elif strategy == 'TTA':
            sampler = TTASampler(budget, model, device, **kwargs_without_device)
            unlabeled_path_list, uncertainty_list, sampling_time = sampler.get_uncertainty(unlabeled_dataloader)

        elif strategy == 'LearningLoss':
            sampler = LearningLossSampler(budget, model, device, **kwargs_without_device)
            num_subset_indices = sampling_params['num_subset_indices']
            subset_indices = list(np.random.choice(position_list, size=min(num_subset_indices, num_unlabeled), replace=False))
            subset_sampler = torch.utils.data.sampler.SubsetRandomSampler(subset_indices)
            subset_dataloader = torch.utils.data.DataLoader(
                unlabeled_dataloader.dataset,
                sampler=subset_sampler,
                batch_size=unlabeled_dataloader.batch_size,
                drop_last=False,
                num_workers=1
            )
            unlabeled_path_list, uncertainty_list, sampling_time = sampler.get_uncertainty(subset_dataloader)

        print('uncertainty_list (unique) = {}'.format(sorted(np.unique(uncertainty_list))))

        if sampling_params is not None and 'RandomPacks' in sampling_params.keys():
            additional_start_time = time.time()
            num_groups = sampling_params['RandomPacks']['num_groups']
            resampling = sampling_params['RandomPacks']['resampling']
            aggregation = sampling_params['RandomPacks']['aggregation']
            position_group_list = generate_random_groups(position_list, num_groups, group_size=budget, resample=resampling)
            aggregated_uncertainty_list = aggregate_group_uncertainty(position_group_list, uncertainty_list, aggregation=aggregation)
            best_group_idx = np.argmax(aggregated_uncertainty_list)
            position_with_highest_uncertainty = position_group_list[best_group_idx]
            unlabeled_path_list = [unlabeled_file_paths[pos] for pos in position_with_highest_uncertainty]
            uncertainty_values = [uncertainty_list[pos] for pos in position_with_highest_uncertainty]
            additional_time = time.time() - additional_start_time
        else:
            additional_start_time = time.time()
            print("[DEBUG] calling select_top... len(positions):", len(position_list))
            print("[DEBUG] type(uncertainty_list[0]):", type(uncertainty_list[0]))
            print("[DEBUG] sample uncertainties first 5:", [float(x) for x in uncertainty_list[:5]])
            position_with_highest_uncertainty = select_top_positions_with_highest_uncertainty(
                position_list, uncertainty_list, num_groups=min(budget, num_unlabeled)
            )

            position_with_highest_uncertainty = select_top_positions_with_highest_uncertainty(
                position_list, uncertainty_list, num_groups=min(budget, num_unlabeled)
            )
            unlabeled_path_list = [unlabeled_file_paths[pos] for pos in position_with_highest_uncertainty]
            uncertainty_values = [uncertainty_list[pos] for pos in position_with_highest_uncertainty]
            additional_time = time.time() - additional_start_time

        save_to_logger(trainer.logger, 'metric', round(additional_time / 60, 2), 'sampling additional time (min)', trainer.current_epoch)
        save_to_logger(trainer.logger, 'list', uncertainty_values, 'uncertainty_values', None)

    total_time = sampling_time + additional_time
    save_to_logger(trainer.logger, 'metric', round(sampling_time / 60, 2), 'sampling time (min)', trainer.current_epoch)
    save_to_logger(trainer.logger, 'metric', round(total_time / 60, 2), 'sampling total time (min)', trainer.current_epoch)
    save_to_logger(trainer.logger, 'list', unlabeled_path_list, 'unlabeled_path_list')

    return unlabeled_path_list, total_time, sampler
