import argparse
import os
import sys
from pathlib import Path
from collections import Counter

sys.path.insert(0, os.getcwd())

import torch
from detectron2.config import get_cfg
from detectron2.data import MetadataCatalog
from detectron2.utils.logger import setup_logger
from cubercnn.config import get_cfg_defaults
from cubercnn import data, util

# ++++++++++++++++++++++++++++++++++++++++++++++++
from detectron2.data import DatasetCatalog
from cubercnn.evaluation.omni3d_evaluation_v2 import Omni3DEvaluationHelper
# ++++++++++++++++++++++++++++++++++++++++++++++++


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config-file', required=True)
    parser.add_argument('--predictions-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('opts', nargs=argparse.REMAINDER)
    args = parser.parse_args()

    cfg = get_cfg()
    get_cfg_defaults(cfg)
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.OUTPUT_DIR = args.output_dir
    cfg.freeze()

    mode = cfg.TEST.CAT_MODE

    if mode == 'novel':
        dataset_names = cfg.DATASETS.TEST_NOVEL
        eval_categories = cfg.DATASETS.CATEGORY_NAMES_NOVEL

    elif mode == 'base':
        dataset_names = cfg.DATASETS.TEST_BASE
        eval_categories = cfg.DATASETS.CATEGORY_NAMES_BASE

    else:
        raise ValueError('Set TEST.CAT_MODE to novel or base.')

    source = Path(args.predictions_dir).resolve()
    output = Path(args.output_dir).resolve()

    if output == source or source in output.parents or output in source.parents:
        raise ValueError(
            'Use a separate output directory outside the prediction directory.'
        )

    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')

    paths = {
        name: source / name / 'instances_predictions.pth'
        for name in dataset_names
    }

    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    output.mkdir(parents=True)

    setup_logger(output=str(output))
    setup_logger(output=str(output), name='cubercnn')

    (output / 'config.yaml').write_text(cfg.dump())

    # Same registration order as train_net.setup().
    filter_settings = data.get_filter_settings_from_cfg(cfg)

    for name in cfg.DATASETS.TRAIN:
        data.simple_register(
            name,
            filter_settings,
            folder_name=cfg.DATASETS.FOLDER_NAME,
            filter_empty=True
        )

    for name in cfg.DATASETS.TEST:
        if name not in cfg.DATASETS.TRAIN:
            data.simple_register(
                name,
                filter_settings,
                folder_name=cfg.DATASETS.FOLDER_NAME,
                filter_empty=False
            )

    metadata = util.load_json(
        str(Path(args.config_file).parent / 'category_meta.json')
    )

    model_meta = MetadataCatalog.get('omni3d_model')
    model_meta.thing_classes = metadata['thing_classes']

    model_meta.thing_dataset_id_to_contiguous_id = {
        int(k): v
        for k, v in metadata['thing_dataset_id_to_contiguous_id'].items()
    }

    # Same evaluation filters as train_net.do_test().
    filter_settings = data.get_filter_settings_from_cfg(cfg)
    filter_settings['visibility_thres'] = cfg.TEST.VISIBILITY_THRES
    filter_settings['truncation_thres'] = cfg.TEST.TRUNCATION_THRES
    filter_settings['min_height_thres'] = 0.0625
    filter_settings['max_depth'] = 1e8

    # ++++++++++++++++++++++++++++++++++++++++++++++++
    helper = Omni3DEvaluationHelper(
        dataset_names,
        filter_settings,
        str(output),
        iter_label='final',
        only_2d=cfg.MODEL.ROI_CUBE_HEAD.LOSS_W_3D == 0.0,
        eval_categories=eval_categories,
        folder_name=cfg.DATASETS.FOLDER_NAME,
    )
    # ++++++++++++++++++++++++++++++++++++++++++++++++

    for name, path in paths.items():

        # load generated prediction files
        predictions = torch.load(
            str(path),
            map_location='cpu',
            weights_only=False
        )

        print(f'{name}: {len(predictions)} image records')

        # saved predictions already contain evaluation-space category IDs
        helper.add_predictions(name, predictions)

        # ++++++++++++++++++++++++++++++++++++++++++++++++
        DatasetCatalog.get(name)
        # ++++++++++++++++++++++++++++++++++++++++++++++++

        # ++++++++++++++++++++++++++++++++++++++++++++++++
        meta = helper.evaluators[name]._metadata

        print()
        print('DEBUG')
        print('='*35)
        print(f'Dataset: {name}')

        print(f'Prediction file: {paths[name]}')
        print(f'images: {len(predictions)}')

        print(f'Prediction categories: {Counter(i["category_id"] for p in predictions for i in p["instances"])}')

        print(f'Metadata classes: {meta.thing_classes}')
        # print(f'Metadata mapping: {meta.thing_dataset_id_to_contiguous_id}')

        print('='*35)
        print()
        # ++++++++++++++++++++++++++++++++++++++++++++++++

        helper.evaluate(name)

    helper.summarize_all()


if __name__ == '__main__':
    main()