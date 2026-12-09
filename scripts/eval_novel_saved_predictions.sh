#!/bin/bash

python tools/eval_saved_predictions.py \
    --config-file configs/OVMono3D_dinov2_SFP.yaml \
    --predictions-dir output/eval/reproduction_novel/inference/iter_final \
    --output-dir outputs/eval/reeval_novel_v1 \
    MODEL.WEIGHTS checkpoints/ovmono3d_lift.pth \
    INPUT.USE_DEPTH True \
    DATASETS.FOLDER_NAME Omni3D_unidepth \
    DATASETS.ORACLE2D_PROMPT gdino \
    TEST.CAT_MODE novel
