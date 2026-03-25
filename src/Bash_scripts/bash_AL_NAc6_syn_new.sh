
echo "Number of arguments: $#"

DATA_DIR="$1"
OUTPUT_DIR="$2"
EXP_ID="$3"
TRAIN_CONFIG="$4"
SAMPLING_CONFIG="$5"
SEED="$6"

echo "DATA_DIR:       $DATA_DIR"
echo "OUTPUT_DIR:     $OUTPUT_DIR"
echo "TRAIN_CONFIG:   $TRAIN_CONFIG"
echo "SAMPLING_CONFIG:$SAMPLING_CONFIG"
echo "SEED:           $SEED"

echo "Starting task..."


INIT_VOLUMES="/home/ghazal/projects/ctb-sbouix/ghazal/Active-learning-project/StochasticBatchAL-main2-scheduler/data/Caudate/preprocessed/Nondiseased-biased/11.h5 \
/home/ghazal/projects/ctb-sbouix/ghazal/Active-learning-project/StochasticBatchAL-main2-scheduler/data/Caudate/preprocessed/Nondiseased-biased/106.h5 \
/home/ghazal/projects/ctb-sbouix/ghazal/Active-learning-project/StochasticBatchAL-main2-scheduler/data/Caudate/preprocessed/Nondiseased-biased/43.h5 \
/home/ghazal/projects/ctb-sbouix/ghazal/Active-learning-project/StochasticBatchAL-main2-scheduler/data/Caudate/preprocessed/Nondiseased-nonbiased/187.h5 \
/home/ghazal/projects/ctb-sbouix/ghazal/Active-learning-project/StochasticBatchAL-main2-scheduler/data/Caudate/preprocessed/Nondiseased-nonbiased/172.h5 \
/home/ghazal/projects/ctb-sbouix/ghazal/Active-learning-project/StochasticBatchAL-main2-scheduler/data/Caudate/preprocessed/Nondiseased-nonbiased/279.h5 \
/home/ghazal/projects/ctb-sbouix/ghazal/Active-learning-project/StochasticBatchAL-main2-scheduler/data/Caudate/preprocessed/Nondiseased-nonbiased/231.h5 \
/home/ghazal/projects/ctb-sbouix/ghazal/Active-learning-project/StochasticBatchAL-main2-scheduler/data/Caudate/preprocessed/Nondiseased-biased/57.h5 \
/home/ghazal/projects/ctb-sbouix/ghazal/Active-learning-project/StochasticBatchAL-main2-scheduler/data/Caudate/preprocessed/Nondiseased-biased/131.h5 \
/home/ghazal/projects/ctb-sbouix/ghazal/Active-learning-project/StochasticBatchAL-main2-scheduler/data/Caudate/preprocessed/Nondiseased-nonbiased/265.h5"





echo "Initial volumes used: $INIT_VOLUMES"

python /home/ghazal/projects/ctb-sbouix/ghazal/Active-learning-project/StochasticBatchAL-main2-scheduler/src/main.py \
  --data_dir $DATA_DIR \
  --output_dir $OUTPUT_DIR \
  --exp_id $EXP_ID \
  --data_config /home/ghazal/projects/ctb-sbouix/ghazal/Active-learning-project/StochasticBatchAL-main2-scheduler/src/Configs/data_config/data_config_NAc6_synthetic_small_new.yaml \
  --train_config $TRAIN_CONFIG \
  --train__file_paths $INIT_VOLUMES \
  --model__out_channels 1 \
  --train__loss__normalize_fct sigmoid \
  --train__loss__n_classes 1 \
  --sampling_config $SAMPLING_CONFIG \
  --model_config /home/ghazal/projects/ctb-sbouix/ghazal/Active-learning-project/StochasticBatchAL-main2-scheduler/src/Configs/model_config_syn.yaml \
  --seed $SEED

echo "Reached end of job file."
