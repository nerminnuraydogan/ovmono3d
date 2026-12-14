import os
import sys
import json
import logging
import importlib
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, os.getcwd())

import torch
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from tqdm import tqdm


# ============================================================
# CONFIGURATION
# ============================================================


from pathlib import Path

GT_DIR = Path("datasets/Omni3D_unidepth")
PRED_DIR = Path("output/eval/verification_base")

DATASET_NAMES = [
    "KITTI",
    "nuScenes",
    "SUNRGBD",
    "ARKitScenes",
    "HyperSim",
    "Objectron",
]

SELECTED_DATASETS = DATASET_NAMES
# SELECTED_DATASETS = ["KITTI"]
# SELECTED_DATASETS = ["KITTI", "nuScenes"]

DATASETS = {
    name: {
        "gt_path": str(GT_DIR / f"{name}_test.json"),
        "pred_path": str(
            PRED_DIR / "inference" / "iter_final" / f"{name}_test"
            / "instances_predictions.pth"
        ),
    }
    for name in SELECTED_DATASETS
}

CATEGORY_META_PATH = "configs/category_meta.json"

OUTPUT_DIR = Path("output/geometric_analysis")

PRED_CATEGORY_SPACE = "contiguous"

IOU_THRESHOLD = 0.5
SCORE_THRESHOLD = 0.0

COMPONENTS = ["xy", "z", "dimensions", "pose"]
ALL_COMPONENTS = ["overall"] + COMPONENTS

DISTANCE_BINS = [0, 5, 10, 20, 40, 60, 80, np.inf]
DISTANCE_LABELS = [
    "0-5m",
    "5-10m",
    "10-20m",
    "20-40m",
    "40-60m",
    "60-80m",
    "80m+",
]

COLORS = [
    "#94A9DB",
    "#E8A0BF",
    "#B5A4D6",
    "#9BC9B0",
    "#E9C49A",
    "#8BC8D4",
]


# ============================================================
# ORIGINAL GEOMETRIC METRICS
# ============================================================

def load_original_metrics():

    for path in Path("cubercnn").rglob("*.py"):

        source = path.read_text(
            encoding="utf-8",
            errors="ignore"
        )

        if (
            "def disentangled_nhd(" in source
            and "def disentangled_iou3d(" in source
        ):

            module_name = ".".join(
                path.with_suffix("").parts
            )

            module = importlib.import_module(module_name)

            print(f"[INFO] Original metrics: {module_name}")

            return (
                module.disentangled_nhd,
                module.disentangled_iou3d,
            )

    raise ImportError(
        "Original disentangled metric functions not found."
    )


disentangled_nhd, disentangled_iou3d = load_original_metrics()


# ============================================================
# RESEARCH QUESTIONS
# ============================================================

QUESTIONS = {
    "overall": [
        "Is the model predicting the object position incorrectly?",
        "Is the model predicting the object depth incorrectly?",
        "Is the model predicting the object dimensions incorrectly?",
        "Is the model predicting the object orientation incorrectly?",
        "Which geometric component produces the largest error?",
    ],

    "distance": [
        "Do geometric errors increase with object distance?",
        "Does depth become more difficult to estimate at long distances?",
        "Which geometric component is most sensitive to distance?",
    ],

    "scale": [
        "Does the model perform worse on smaller objects?",
        "Does the visible object size affect geometric accuracy?",
    ],

    "occlusion": [
        "Does occlusion increase geometric errors?",
        "Does reduced object visibility affect depth estimation?",
    ],

    "truncation": [
        "Does partial visibility outside the image affect 3D prediction?",
        "Are truncated objects more difficult to reconstruct?",
    ],

    "category": [
        "Which object categories are more difficult to predict?",
        "Do different categories have different geometric failure patterns?",
    ],

    "image_position": [
        "Do geometric errors increase near image boundaries?",
        "Does object position within the image affect 3D localization?",
    ],

    "depth_bias": [
        "Does the model underestimate or overestimate object depth?",
        "Does depth bias change with object distance?",
    ],

    "confidence": [
        "Do high-confidence detections produce more accurate 3D boxes?",
        "Can detection confidence indicate geometric reliability?",
    ],

    "comparison": [
        "Is depth error dominant across all datasets?",
        "Do indoor and outdoor datasets exhibit different error patterns?",
        "Do similar geometric problems occur across different datasets?",
        "Are geometric errors related to distance, scale or object category?",
    ],

    "future": [
        "Is the depth estimation model producing incorrect depth?",
        "Is the lifting module using depth information incorrectly?",
        "These questions require additional controlled experiments.",
    ],
}


# ============================================================
# UTILITIES
# ============================================================

def load_json(path):

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, content):

    def convert(value):

        if isinstance(value, dict):
            return {
                str(k): convert(v)
                for k, v in value.items()
            }

        if isinstance(value, (list, tuple)):
            return [convert(v) for v in value]

        if isinstance(value, np.generic):
            return convert(value.item())

        if isinstance(value, float):
            return value if np.isfinite(value) else None

        return value

    with open(path, "w", encoding="utf-8") as f:

        json.dump(
            convert(content),
            f,
            indent=4,
            allow_nan=False,
        )


def create_logger(output_dir, name):

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)

    formatter = logging.Formatter(
        "[%(levelname)s] %(message)s"
    )

    file_handler = logging.FileHandler(
        output_dir / "analysis.log",
        mode="w",
        encoding="utf-8",
    )

    stream_handler = logging.StreamHandler()

    file_handler.setFormatter(formatter)
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)

    return logger


def log_questions(logger, key):

    logger.info("")
    logger.info("=" * 70)

    for question in QUESTIONS[key]:
        logger.info(question)

    logger.info("=" * 70)


def xywh_to_xyxy(box):

    x, y, w, h = map(float, box)

    return np.array(
        [x, y, x + w, y + h],
        dtype=np.float64,
    )


def iou2d(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])

    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = (
        max(0, x2 - x1)
        * max(0, y2 - y1)
    )

    area1 = (
        max(0, box1[2] - box1[0])
        * max(0, box1[3] - box1[1])
    )

    area2 = (
        max(0, box2[2] - box2[0])
        * max(0, box2[3] - box2[1])
    )

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0.0


def get_gt_bbox(annotation):

    for key in ["bbox2D_tight", "bbox2D_proj"]:

        box = annotation.get(key)

        if box is None:
            continue

        box = np.asarray(box, dtype=float)

        if (
            box.shape == (4,)
            and np.isfinite(box).all()
            and box[2] > box[0]
            and box[3] > box[1]
        ):
            return box

    return None


def get_geometry(annotation, prediction=False):

    center = np.asarray(
        annotation["center_cam"],
        dtype=float,
    )

    dimensions = np.asarray(
        annotation["dimensions"],
        dtype=float,
    )

    pose_key = "pose" if prediction else "R_cam"

    pose = np.asarray(
        annotation[pose_key],
        dtype=float,
    )

    depth = float(
        annotation.get("depth", center[2])
    )

    return {
        "xy": center[:2].tolist(),
        "z": depth,
        "dimensions": dimensions.tolist(),
        "pose": pose.tolist(),
    }


def valid_geometry(annotation, prediction=False):

    try:

        box = get_geometry(annotation, prediction)

        center = np.asarray(
            annotation["center_cam"],
            dtype=float,
        )

        dimensions = np.asarray(box["dimensions"])
        pose = np.asarray(box["pose"])

        return (
            center.shape == (3,)
            and np.isfinite(center).all()
            and dimensions.shape == (3,)
            and np.isfinite(dimensions).all()
            and np.all(dimensions > 0)
            and pose.shape == (3, 3)
            and np.isfinite(pose).all()
            and np.isfinite(box["z"])
            and box["z"] > 0
        )

    except (KeyError, ValueError, TypeError):
        return False


def get_optional_value(annotation, key):

    value = annotation.get(key)

    if value is None:
        return np.nan

    try:

        value = float(value)

        if not np.isfinite(value):
            return np.nan

        if value < 0 or value > 1:
            return np.nan

        return value

    except (TypeError, ValueError):
        return np.nan


# ============================================================
# CATEGORY MAPPING
# ============================================================

def load_category_mapping():

    metadata = load_json(CATEGORY_META_PATH)

    dataset_to_contiguous = {
        int(k): int(v)
        for k, v in metadata[
            "thing_dataset_id_to_contiguous_id"
        ].items()
    }

    contiguous_to_dataset = {
        v: k
        for k, v in dataset_to_contiguous.items()
    }

    return contiguous_to_dataset, metadata["thing_classes"]


def prediction_category_id(prediction, mapping):

    category_id = int(prediction["category_id"])

    if PRED_CATEGORY_SPACE == "dataset":
        return category_id

    if PRED_CATEGORY_SPACE == "contiguous":

        if category_id not in mapping:

            raise ValueError(
                f"Unknown contiguous category ID: {category_id}"
            )

        return mapping[category_id]

    raise ValueError("Invalid PRED_CATEGORY_SPACE")


# ============================================================
# ONE-TO-ONE MATCHING
# ============================================================

def match_predictions(predictions, ground_truth, mapping):

    predictions = sorted(
        predictions,
        key=lambda x: x["score"],
        reverse=True,
    )

    gt_by_category = defaultdict(list)

    for index, gt in enumerate(ground_truth):

        gt_by_category[int(gt["category_id"])].append(
            (index, gt)
        )

    used_gt = set()
    matches = []

    for pred in predictions:

        if pred["score"] < SCORE_THRESHOLD:
            continue

        category_id = prediction_category_id(
            pred,
            mapping,
        )

        pred_bbox = xywh_to_xyxy(pred["bbox"])

        best_iou = 0.0
        best_index = None
        best_gt = None

        for index, gt in gt_by_category[category_id]:

            if index in used_gt:
                continue

            gt_bbox = get_gt_bbox(gt)

            overlap = iou2d(pred_bbox, gt_bbox)

            if overlap > best_iou:

                best_iou = overlap
                best_index = index
                best_gt = gt

        if (
            best_gt is not None
            and best_iou >= IOU_THRESHOLD
        ):

            used_gt.add(best_index)

            matches.append(
                (pred, best_gt, best_iou)
            )

    return matches


# ============================================================
# PER-INSTANCE GEOMETRIC ANALYSIS
# ============================================================

def analyze_instance(
    pred,
    gt,
    overlap,
    image,
    category_name,
    dataset_name,
):

    pred_box = get_geometry(pred, prediction=True)
    gt_box = get_geometry(gt)

    nhd = disentangled_nhd(
        pred_box,
        gt_box,
        COMPONENTS,
    )

    iou3d = disentangled_iou3d(
        pred_box,
        gt_box,
        COMPONENTS,
    )

    pred_center = np.asarray(
        pred["center_cam"],
        dtype=float,
    )

    gt_center = np.asarray(
        gt["center_cam"],
        dtype=float,
    )

    center_error = pred_center - gt_center

    pred_dimensions = np.asarray(
        pred["dimensions"],
        dtype=float,
    )

    gt_dimensions = np.asarray(
        gt["dimensions"],
        dtype=float,
    )

    dimension_error = (
        pred_dimensions - gt_dimensions
    )

    gt_depth = gt_box["z"]
    pred_depth = pred_box["z"]

    depth_error = pred_depth - gt_depth

    width = float(image["width"])
    height = float(image["height"])

    bbox = get_gt_bbox(gt)

    bbox_width = bbox[2] - bbox[0]
    bbox_height = bbox[3] - bbox[1]

    center_x = (bbox[0] + bbox[2]) / 2
    center_y = (bbox[1] + bbox[3]) / 2

    normalized_x = center_x / width
    normalized_y = center_y / height

    normalized_area = (
        bbox_width * bbox_height
        / (width * height)
    )

    radial_position = np.sqrt(
        (normalized_x - 0.5) ** 2
        + (normalized_y - 0.5) ** 2
    ) / np.sqrt(0.5)

    visibility = get_optional_value(
        gt,
        "visibility",
    )

    truncation = get_optional_value(
        gt,
        "truncation",
    )

    row = {
        "dataset": dataset_name,
        "image_id": int(gt["image_id"]),
        "annotation_id": gt.get("id"),
        "category_id": int(gt["category_id"]),
        "category": category_name,

        "score": float(pred["score"]),
        "iou2d": float(overlap),

        "gt_depth": gt_depth,
        "pred_depth": pred_depth,

        "depth_signed_error": depth_error,
        "depth_absolute_error": abs(depth_error),

        "depth_relative_error": (
            abs(depth_error) / gt_depth
        ),

        "x_signed_error": center_error[0],
        "y_signed_error": center_error[1],

        "xy_absolute_error": np.linalg.norm(
            center_error[:2]
        ),

        "center_3d_error": np.linalg.norm(
            center_error
        ),

        "dimension_0_absolute_error": abs(
            dimension_error[0]
        ),

        "dimension_1_absolute_error": abs(
            dimension_error[1]
        ),

        "dimension_2_absolute_error": abs(
            dimension_error[2]
        ),

        "dimension_relative_error": np.mean(
            np.abs(dimension_error) / gt_dimensions
        ),

        "visibility": visibility,

        "occlusion": (
            1.0 - visibility
            if np.isfinite(visibility)
            else np.nan
        ),

        "truncation": truncation,

        "bbox_width": bbox_width,
        "bbox_height": bbox_height,

        "bbox_area": bbox_width * bbox_height,
        "normalized_area": normalized_area,

        "normalized_x": normalized_x,
        "normalized_y": normalized_y,

        "radial_position": radial_position,
    }

    for component in ALL_COMPONENTS:

        row[f"nhd_{component}"] = float(
            nhd[component]
        )

        row[f"iou3d_{component}"] = float(
            iou3d[component]
        )

    return row


# ============================================================
# GROUPING
# ============================================================

def add_groups(df):

    df["distance_group"] = pd.cut(
        df["gt_depth"],
        bins=DISTANCE_BINS,
        labels=DISTANCE_LABELS,
        include_lowest=True,
        right=False,
    )

    df["scale_group"] = pd.cut(
        df["normalized_area"],
        bins=[0, 0.001, 0.01, 0.05, np.inf],
        labels=[
            "very_small",
            "small",
            "medium",
            "large",
        ],
        include_lowest=True,
        right=False,
    )

    df["occlusion_group"] = pd.cut(
        df["occlusion"],
        bins=[0, 0.01, 0.25, 0.50, 1.01],
        labels=[
            "none",
            "low",
            "medium",
            "high",
        ],
        include_lowest=True,
        right=False,
    )

    df["truncation_group"] = pd.cut(
        df["truncation"],
        bins=[0, 0.01, 0.25, 0.50, 1.01],
        labels=[
            "none",
            "low",
            "medium",
            "high",
        ],
        include_lowest=True,
        right=False,
    )

    df["position_group"] = pd.cut(
        df["radial_position"],
        bins=[0, 0.33, 0.66, np.inf],
        labels=[
            "center",
            "intermediate",
            "boundary",
        ],
        include_lowest=True,
        right=False,
    )

    df["confidence_group"] = pd.cut(
        df["score"],
        bins=[0, 0.25, 0.50, 0.75, 1.01],
        labels=[
            "0.00-0.25",
            "0.25-0.50",
            "0.50-0.75",
            "0.75-1.00",
        ],
        include_lowest=True,
        right=False,
    )

    return df


# ============================================================
# STATISTICS
# ============================================================

METRIC_COLUMNS = (
    [f"nhd_{c}" for c in ALL_COMPONENTS]
    + [f"iou3d_{c}" for c in ALL_COMPONENTS]
    + [
        "depth_signed_error",
        "depth_absolute_error",
        "depth_relative_error",
        "xy_absolute_error",
        "center_3d_error",
        "dimension_relative_error",
        "iou2d",
        "score",
    ]
)


def calculate_statistics(df):

    results = {"count": int(len(df))}

    for column in METRIC_COLUMNS:

        values = (
            pd.to_numeric(
                df[column],
                errors="coerce",
            )
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )

        if len(values) == 0:
            continue

        results[column] = {
            "count": int(len(values)),
            "mean": float(values.mean()),
            "median": float(values.median()),
            "std": float(values.std(ddof=0)),
            "min": float(values.min()),
            "max": float(values.max()),
            "p90": float(values.quantile(0.90)),
            "p95": float(values.quantile(0.95)),
        }

    return results


def flatten_statistics(stats):

    result = {}

    for key, value in stats.items():

        if isinstance(value, dict):

            for stat, number in value.items():
                result[f"{key}_{stat}"] = number

        else:
            result[key] = value

    return result


def grouped_analysis(
    df,
    column,
    analysis_name,
    question_key,
    output_dir,
    logger,
):

    log_questions(logger, question_key)

    results = {}
    csv_rows = []

    grouped = df.groupby(
        column,
        observed=True,
        dropna=False,
    )

    for name, group in grouped:

        label = (
            "unknown"
            if pd.isna(name)
            else str(name)
        )

        stats = calculate_statistics(group)

        results[label] = stats

        csv_rows.append({
            "group": label,
            **flatten_statistics(stats),
        })

        logger.info(
            f"{label:20s} | "
            f"N={len(group):6d} | "
            f"NHD={group['nhd_overall'].mean():.4f} | "
            f"IoU3D={group['iou3d_overall'].mean():.4f} | "
            f"Depth MAE="
            f"{group['depth_absolute_error'].mean():.4f} m"
        )

    save_json(
        output_dir / f"per_{analysis_name}.json",
        {
            "info": QUESTIONS[question_key],
            "results": results,
        },
    )

    table = pd.DataFrame(csv_rows)

    table.to_csv(
        output_dir / f"per_{analysis_name}.csv",
        index=False,
    )

    return table


# ============================================================
# VISUALIZATIONS
# ============================================================

def save_figure(path):

    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_components(df, output_dir):

    for metric in ["nhd", "iou3d"]:

        values = [
            df[f"{metric}_{component}"].mean()
            for component in ALL_COMPONENTS
        ]

        plt.figure(figsize=(8, 5))

        bars = plt.bar(
            ALL_COMPONENTS,
            values,
            color=COLORS[:5],
        )

        plt.bar_label(
            bars,
            fmt="%.3f",
            padding=3,
        )

        plt.ylabel(metric.upper())

        plt.title(
            f"Geometric Components — {metric.upper()}"
        )

        plt.grid(axis="y", alpha=0.2)
        plt.margins(y=0.15)

        save_figure(
            output_dir / f"components_{metric}.png"
        )


def plot_grouped(table, name, output_dir):

    if table.empty:
        return

    for metric in [
        "nhd_overall_mean",
        "iou3d_overall_mean",
        "depth_absolute_error_mean",
    ]:

        if metric not in table:
            continue

        plt.figure(
            figsize=(max(8, len(table) * 0.55), 5)
        )

        labels = table["group"].astype(str)

        bars = plt.bar(
            labels,
            table[metric],
            color=COLORS[0],
        )

        if len(table) <= 15:

            plt.bar_label(
                bars,
                labels=[
                    f"n={n}"
                    for n in table["count"]
                ],
                fontsize=8,
                padding=3,
            )

        plt.xticks(rotation=45, ha="right")
        plt.ylabel(metric.replace("_", " "))
        plt.title(name.replace("_", " ").title())
        plt.grid(axis="y", alpha=0.2)
        plt.margins(y=0.15)

        save_figure(
            output_dir / f"{name}_{metric}.png"
        )


def plot_depth(df, output_dir):

    plt.figure(figsize=(7, 7))

    plt.scatter(
        df["gt_depth"],
        df["pred_depth"],
        s=5,
        alpha=0.25,
        color=COLORS[0],
    )

    max_depth = max(
        df["gt_depth"].max(),
        df["pred_depth"].max(),
    )

    plt.plot(
        [0, max_depth],
        [0, max_depth],
        "--",
        color="gray",
    )

    plt.xlabel("Ground Truth Depth (m)")
    plt.ylabel("Predicted Depth (m)")
    plt.title("Predicted vs Ground Truth Depth")
    plt.grid(alpha=0.2)

    save_figure(
        output_dir / "predicted_vs_gt_depth.png"
    )

    plt.figure(figsize=(9, 5))

    plt.scatter(
        df["gt_depth"],
        df["depth_signed_error"],
        s=5,
        alpha=0.25,
        color=COLORS[1],
    )

    plt.axhline(0, linestyle="--", color="gray")

    plt.xlabel("Ground Truth Depth (m)")
    plt.ylabel("Predicted - GT Depth (m)")
    plt.title("Depth Bias vs Distance")
    plt.grid(alpha=0.2)

    save_figure(
        output_dir / "depth_bias_vs_distance.png"
    )

    plt.figure(figsize=(8, 5))

    plt.hist(
        df["depth_signed_error"],
        bins=80,
        color=COLORS[2],
        edgecolor="white",
    )

    plt.axvline(0, linestyle="--", color="gray")

    plt.xlabel("Signed Depth Error (m)")
    plt.ylabel("Count")
    plt.title("Depth Error Distribution")

    save_figure(
        output_dir / "depth_error_distribution.png"
    )


def plot_image_position(df, output_dir):

    for metric in [
        "nhd_overall",
        "depth_absolute_error",
    ]:

        plt.figure(figsize=(9, 6))

        plot = plt.scatter(
            df["normalized_x"],
            df["normalized_y"],
            c=df[metric],
            s=12,
            alpha=0.6,
            cmap="viridis",
        )

        plt.colorbar(
            plot,
            label=metric,
        )

        plt.xlim(0, 1)
        plt.ylim(1, 0)

        plt.xlabel("Normalized Image X")
        plt.ylabel("Normalized Image Y")
        plt.title("Geometric Error Across Image")

        save_figure(
            output_dir / f"image_position_{metric}.png"
        )


# ============================================================
# DATASET ANALYSIS
# ============================================================

def analyze_dataset(name, settings, mapping, classes):

    output_dir = OUTPUT_DIR / name
    plots_dir = output_dir / "plots"

    plots_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    logger = create_logger(output_dir, name)

    logger.info(f"Dataset: {name}")
    logger.info(f"GT: {settings['gt_path']}")
    logger.info(f"Predictions: {settings['pred_path']}")

    logger.info(
        f"Prediction category space: {PRED_CATEGORY_SPACE}"
    )

    logger.info(
        f"2D IoU threshold: {IOU_THRESHOLD}"
    )

    logger.info(
        "Matching: category-aware, confidence-ordered, "
        "one-to-one 2D IoU matching."
    )

    logger.info(
        "Geometric metrics are calculated only for "
        "matched objects."
    )

    gt_data = load_json(settings["gt_path"])

    predictions = torch.load(
        settings["pred_path"],
        map_location="cpu",
        weights_only=False,
    )

    images = {
        int(image["id"]): image
        for image in gt_data["images"]
    }

    categories = {
        int(category["id"]): category["name"]
        for category in gt_data["categories"]
    }

    for contiguous_id, dataset_id in mapping.items():

        if dataset_id not in categories:
            continue

        expected = classes[contiguous_id]
        actual = categories[dataset_id]

        if expected != actual:

            raise ValueError(
                f"Category mapping mismatch: "
                f"{dataset_id}: {expected} != {actual}"
            )

    gt_by_image = defaultdict(list)

    invalid_gt = 0
    excluded_gt = 0

    for gt in gt_data["annotations"]:

        if (
            not gt.get("valid3D", True)
            or gt.get("behind_camera", False)
            or gt.get("ignore", False)
            or gt.get("iscrowd", False)
        ):

            excluded_gt += 1
            continue

        if (
            not valid_geometry(gt)
            or get_gt_bbox(gt) is None
        ):

            invalid_gt += 1
            continue

        gt_by_image[int(gt["image_id"])].append(gt)

    total_gt = sum(
        len(items)
        for items in gt_by_image.values()
    )

    total_predictions = sum(
        len(item["instances"])
        for item in predictions
    )

    logger.info(f"GT images: {len(images)}")
    logger.info(f"Prediction images: {len(predictions)}")
    logger.info(f"Valid GT objects: {total_gt}")
    logger.info(f"Excluded GT objects: {excluded_gt}")
    logger.info(f"Invalid GT objects: {invalid_gt}")
    logger.info(f"Total predictions: {total_predictions}")

    prediction_image_ids = {
        int(item["image_id"])
        for item in predictions
    }

    missing_images = set(images) - prediction_image_ids
    unknown_images = prediction_image_ids - set(images)

    logger.info(
        f"Missing prediction images: {len(missing_images)}"
    )

    logger.info(
        f"Unknown prediction images: {len(unknown_images)}"
    )

    if unknown_images:

        raise ValueError(
            "Prediction and GT image IDs do not match."
        )

    if len(prediction_image_ids) != len(predictions):

        raise ValueError(
            "Duplicate prediction image records."
        )

    rows = []

    invalid_predictions = 0
    metric_failures = 0
    matched_count = 0

    with torch.no_grad():

        for item in tqdm(
            predictions,
            desc=f"Analyzing {name}",
            unit="image",
        ):

            image_id = int(item["image_id"])

            image = images[image_id]

            valid_predictions = []

            for pred in item["instances"]:

                if not valid_geometry(
                    pred,
                    prediction=True,
                ):

                    invalid_predictions += 1
                    continue

                bbox = np.asarray(
                    pred["bbox"],
                    dtype=float,
                )

                if (
                    bbox.shape != (4,)
                    or not np.isfinite(bbox).all()
                    or bbox[2] <= 0
                    or bbox[3] <= 0
                    or not np.isfinite(pred["score"])
                ):

                    invalid_predictions += 1
                    continue

                valid_predictions.append(pred)

            matches = match_predictions(
                valid_predictions,
                gt_by_image[image_id],
                mapping,
            )

            matched_count += len(matches)

            for pred, gt, overlap in matches:

                category_name = categories.get(
                    int(gt["category_id"]),
                    "unknown",
                )

                try:

                    row = analyze_instance(
                        pred,
                        gt,
                        overlap,
                        image,
                        category_name,
                        name,
                    )

                    rows.append(row)

                except Exception as error:

                    metric_failures += 1

                    logger.warning(
                        f"Metric failure: "
                        f"image={image_id}, "
                        f"annotation={gt.get('id')}, "
                        f"error={error}"
                    )

    coverage = {
        "total_gt_images": len(images),
        "prediction_images": len(predictions),
        "missing_prediction_images": len(missing_images),
        "total_valid_gt": total_gt,
        "excluded_gt": excluded_gt,
        "invalid_gt": invalid_gt,
        "total_predictions": total_predictions,
        "invalid_predictions": invalid_predictions,
        "matched_objects": matched_count,
        "analyzed_objects": len(rows),
        "metric_failures": metric_failures,
        "unmatched_gt": total_gt - matched_count,

        "gt_matching_coverage": (
            matched_count / total_gt
            if total_gt > 0
            else 0
        ),
    }

    logger.info("")
    logger.info("MATCHING SUMMARY")

    for key, value in coverage.items():
        logger.info(f"{key}: {value}")

    save_json(
        output_dir / "matching_summary.json",
        coverage,
    )

    if not rows:

        logger.error("No valid matched objects found.")
        return None

    df = pd.DataFrame(rows)
    df = add_groups(df)

    df.to_csv(
        output_dir / "per_instance.csv",
        index=False,
    )

    log_questions(logger, "overall")

    stats = calculate_statistics(df)

    for component in ALL_COMPONENTS:

        logger.info(
            f"{component:12s} | "
            f"NHD={df[f'nhd_{component}'].mean():.4f} | "
            f"IoU3D={df[f'iou3d_{component}'].mean():.4f}"
        )

    save_json(
        output_dir / "summary.json",
        {
            "dataset": name,
            "info": QUESTIONS["overall"],
            "matching": coverage,
            "results": stats,
            "future_questions": QUESTIONS["future"],
        },
    )

    analyses = [
        ("distance_group", "distance", "distance"),
        ("scale_group", "scale", "scale"),
        ("occlusion_group", "occlusion", "occlusion"),
        ("truncation_group", "truncation", "truncation"),
        ("category", "category", "category"),
        (
            "position_group",
            "image_position",
            "image_position",
        ),
        (
            "confidence_group",
            "confidence",
            "confidence",
        ),
    ]

    for column, analysis_name, question_key in analyses:

        table = grouped_analysis(
            df,
            column,
            analysis_name,
            question_key,
            output_dir,
            logger,
        )

        plot_grouped(
            table,
            analysis_name,
            plots_dir,
        )

    log_questions(logger, "depth_bias")

    depth_bias = {
        "mean_signed_error": float(
            df["depth_signed_error"].mean()
        ),

        "median_signed_error": float(
            df["depth_signed_error"].median()
        ),

        "mean_absolute_error": float(
            df["depth_absolute_error"].mean()
        ),

        "rmse": float(
            np.sqrt(
                np.mean(df["depth_signed_error"] ** 2)
            )
        ),

        "mean_relative_error": float(
            df["depth_relative_error"].mean()
        ),

        "underestimated_ratio": float(
            (df["depth_signed_error"] < 0).mean()
        ),

        "overestimated_ratio": float(
            (df["depth_signed_error"] > 0).mean()
        ),
    }

    for key, value in depth_bias.items():
        logger.info(f"{key}: {value:.6f}")

    save_json(
        output_dir / "depth_bias.json",
        {
            "info": QUESTIONS["depth_bias"],
            "results": depth_bias,
        },
    )

    plot_components(df, plots_dir)
    plot_depth(df, plots_dir)
    plot_image_position(df, plots_dir)

    log_questions(logger, "future")

    logger.info("Analysis completed.")

    return df


# ============================================================
# CROSS-DATASET COMPARISON
# ============================================================

def compare_datasets(results):

    output_dir = OUTPUT_DIR / "comparison"

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    logger = create_logger(
        output_dir,
        "comparison",
    )

    log_questions(logger, "comparison")

    summaries = {}
    csv_rows = []

    for name, df in results.items():

        stats = calculate_statistics(df)

        summaries[name] = stats

        csv_rows.append({
            "dataset": name,
            **flatten_statistics(stats),
        })

        logger.info(
            f"{name:15s} | "
            f"N={len(df):6d} | "
            f"NHD={df['nhd_overall'].mean():.4f} | "
            f"IoU3D={df['iou3d_overall'].mean():.4f} | "
            f"Depth MAE="
            f"{df['depth_absolute_error'].mean():.4f} m"
        )

    save_json(
        output_dir / "dataset_comparison.json",
        {
            "info": QUESTIONS["comparison"],
            "results": summaries,
        },
    )

    pd.DataFrame(csv_rows).to_csv(
        output_dir / "dataset_comparison.csv",
        index=False,
    )

    combined = pd.concat(
        results.values(),
        ignore_index=True,
    )

    combined.to_csv(
        output_dir / "all_instances.csv",
        index=False,
    )

    names = list(results.keys())

    x = np.arange(len(names))
    bar_width = 0.16

    for metric in ["nhd", "iou3d"]:

        plt.figure(figsize=(12, 6))

        for index, component in enumerate(
            ALL_COMPONENTS
        ):

            values = [
                results[name][
                    f"{metric}_{component}"
                ].mean()
                for name in names
            ]

            plt.bar(
                x + (index - 2) * bar_width,
                values,
                width=bar_width,
                label=component,
                color=COLORS[index],
            )

        plt.xticks(x, names)
        plt.ylabel(metric.upper())
        plt.title(
            f"Cross-Dataset Geometric Error — {metric.upper()}"
        )

        plt.legend()
        plt.grid(axis="y", alpha=0.2)

        save_figure(
            output_dir / f"comparison_{metric}.png"
        )

    for metric in [
        "nhd_overall",
        "nhd_z",
        "iou3d_overall",
        "depth_absolute_error",
        "depth_relative_error",
        "depth_signed_error",
    ]:

        plt.figure(figsize=(11, 6))

        for index, (name, df) in enumerate(
            results.items()
        ):

            grouped = (
                df.groupby(
                    "distance_group",
                    observed=True,
                )[metric]
                .mean()
                .reindex(DISTANCE_LABELS)
            )

            plt.plot(
                DISTANCE_LABELS,
                grouped.values,
                marker="o",
                label=name,
                color=COLORS[index % len(COLORS)],
            )

        plt.xlabel("Ground Truth Distance")
        plt.ylabel(metric.replace("_", " "))
        plt.title("Distance-Based Dataset Comparison")

        plt.legend()
        plt.grid(alpha=0.2)

        save_figure(
            output_dir / f"distance_comparison_{metric}.png"
        )

    distance_table = (
        combined.groupby(
            ["dataset", "distance_group"],
            observed=True,
        )
        .agg(
            count=("gt_depth", "size"),
            nhd=("nhd_overall", "mean"),
            nhd_z=("nhd_z", "mean"),
            iou3d=("iou3d_overall", "mean"),
            depth_mae=("depth_absolute_error", "mean"),
            depth_bias=("depth_signed_error", "mean"),
        )
        .reset_index()
    )

    distance_table.to_csv(
        output_dir / "distance_comparison.csv",
        index=False,
    )

    logger.info("Cross-dataset comparison completed.")


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    mapping, classes = load_category_mapping()

    results = {}

    for name, settings in DATASETS.items():

        if not settings["gt_path"]:
            print(f"[INFO] Skipping {name}: GT path empty.")
            continue

        if not settings["pred_path"]:
            print(f"[INFO] Skipping {name}: prediction path empty.")
            continue

        for key in ["gt_path", "pred_path"]:

            if not Path(settings[key]).is_file():
                raise FileNotFoundError(settings[key])

        df = analyze_dataset(
            name,
            settings,
            mapping,
            classes,
        )

        if df is not None:
            results[name] = df

    if results:
        compare_datasets(results)

    print("\n" + "=" * 70)
    print("GEOMETRIC ERROR ANALYSIS COMPLETED")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()