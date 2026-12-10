python tools/eval_saved_predictions.py \
    --config-file configs/OVMono3D_dinov2_SFP.yaml \
    --predictions-dir output/eval/reproduction_base/inference/iter_final \
    --output-dir outputs/eval/verification_base \
    INPUT.USE_DEPTH True \
    DATASETS.FOLDER_NAME Omni3D_unidepth \
    TEST.ORACLE2D False \
    TEST.CAT_MODE base