import json
import cv2
import numpy as np
from pathlib import Path
from collections import defaultdict


ROOT = Path("datasets")
OUTPUT = Path("visualizations")

NUM_IMAGES = 15

DEPTH_MIN = 0.0
DEPTH_MAX = 80.0
NEAR_PLANE = 0.1

BACKGROUND = (25, 25, 25)
TEXT_COLOR = (255, 255, 255)


DATASETS = {
    "KITTI": {
        "json": ROOT / "Omni3D_unidepth/KITTI_test.json",
        "depth_model": "UniDepth V2",
        "depth_folder": "unidepth",
    },
    "nuScenes": {
        "json": ROOT / "Omni3D_unidepth/nuScenes_test.json",
        "depth_model": "UniDepth V2",
        "depth_folder": "unidepth",
    },
    "Cityscapes3D": {
        "json": ROOT / "Omni3D_unidepth/Cityscapes3D_test.json",
        "depth_model": "UniDepth V2",
        "depth_folder": "unidepth",
    },
}


CLASS_COLORS = {
    "car":          "#A8D8EA",
    "truck":        "#FFB7C5",
    "bus":          "#CDB4DB",
    "pedestrian":   "#B8E0B5",
    "bicycle":      "#FFE5A5",
    "motorcycle":   "#FFCCB3",
    "tram":         "#B5B9F5",
    "trailer":      "#A8E6CF",
    "van":          "#E8B4D8",
    "barrier":      "#D4C4B0",
    "traffic cone": "#F7B77E",
    "other":        "#D5DCE5",
}


CUBOID_EDGES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
]


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_path(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def get_class_color(category):
    category = str(category).lower().strip()
    category = category.replace("_", " ")

    hex_color = CLASS_COLORS.get(
        category,
        CLASS_COLORS["other"]
    ).lstrip("#")

    r, g, b = (
        int(hex_color[i:i + 2], 16)
        for i in (0, 2, 4)
    )

    return b, g, r


def draw_label(img, label, x, y, color):
    h, w = img.shape[:2]

    font_scale = max(0.4, w / 2400)

    (tw, th), baseline = cv2.getTextSize(
        label,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        1
    )

    x = int(np.clip(
        x, 0, max(0, w - tw - 8)
    ))

    y = int(np.clip(
        y, th + baseline + 6, h - 1
    ))

    cv2.rectangle(
        img,
        (x, y - th - baseline - 6),
        (min(x + tw + 8, w - 1), y),
        color,
        -1
    )

    cv2.putText(
        img,
        label,
        (x + 4, y - baseline - 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (25, 25, 25),
        1,
        cv2.LINE_AA
    )


def project_points(points, K):
    points = np.asarray(
        points,
        dtype=np.float64
    )

    K = np.asarray(
        K,
        dtype=np.float64
    )

    projected = (K @ points.T).T

    return projected[:, :2] / projected[:, 2:3]


def clip_edge_near_plane(p1, p2):
    p1 = p1.copy()
    p2 = p2.copy()

    z1 = p1[2]
    z2 = p2[2]

    if z1 < NEAR_PLANE and z2 < NEAR_PLANE:
        return None

    if z1 < NEAR_PLANE:
        t = (NEAR_PLANE - z1) / (z2 - z1)
        p1 = p1 + t * (p2 - p1)

    elif z2 < NEAR_PLANE:
        t = (NEAR_PLANE - z2) / (z1 - z2)
        p2 = p2 + t * (p1 - p2)

    return p1, p2


def draw_box3d(img, corners, K, label, color):
    corners = np.asarray(
        corners,
        dtype=np.float64
    )

    if corners.shape != (8, 3):
        return False

    if not np.isfinite(corners).all():
        return False

    h, w = img.shape[:2]

    thickness = max(2, int(w / 1000))

    visible_points = []

    for i, j in CUBOID_EDGES:

        edge = clip_edge_near_plane(
            corners[i],
            corners[j]
        )

        if edge is None:
            continue

        projected = project_points(edge, K)

        if not np.isfinite(projected).all():
            continue

        projected = np.clip(
            projected,
            -1000000,
            1000000
        )

        p1 = tuple(
            np.round(projected[0])
            .astype(int)
            .tolist()
        )

        p2 = tuple(
            np.round(projected[1])
            .astype(int)
            .tolist()
        )

        visible, pt1, pt2 = cv2.clipLine(
            (0, 0, w, h),
            p1,
            p2
        )

        if not visible:
            continue

        cv2.line(
            img,
            pt1,
            pt2,
            color,
            thickness,
            cv2.LINE_AA
        )

        visible_points.extend([pt1, pt2])

    if not visible_points:
        return False

    visible_points = np.asarray(visible_points)

    draw_label(
        img,
        label,
        visible_points[:, 0].min(),
        visible_points[:, 1].min(),
        color
    )

    return True


def add_title(img, title, subtitle=""):
    canvas = cv2.copyMakeBorder(
        img,
        65, 0, 0, 0,
        cv2.BORDER_CONSTANT,
        value=BACKGROUND
    )

    cv2.putText(
        canvas,
        title,
        (12, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        TEXT_COLOR,
        1,
        cv2.LINE_AA
    )

    cv2.putText(
        canvas,
        subtitle,
        (12, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (180, 180, 180),
        1,
        cv2.LINE_AA
    )

    return canvas


def add_message(img, message):
    img = img.copy()

    h, w = img.shape[:2]

    font_scale = max(0.5, w / 1800)

    (tw, th), _ = cv2.getTextSize(
        message,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        1
    )

    x = max(5, (w - tw) // 2)
    y = h // 2

    cv2.rectangle(
        img,
        (max(0, x - 10), y - th - 10),
        (min(w - 1, x + tw + 10), y + 10),
        BACKGROUND,
        -1
    )

    cv2.putText(
        img,
        message,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        TEXT_COLOR,
        1,
        cv2.LINE_AA
    )

    return img


def visualize_depth(depth, shape):
    depth = np.squeeze(depth).astype(np.float32)

    if depth.ndim != 2:
        raise ValueError(
            f"Invalid depth shape: {depth.shape}"
        )

    valid = np.isfinite(depth) & (depth > 0)

    normalized = np.zeros_like(
        depth,
        dtype=np.uint8
    )

    normalized[valid] = (
        np.clip(
            (depth[valid] - DEPTH_MIN) /
            (DEPTH_MAX - DEPTH_MIN),
            0,
            1
        ) * 255
    ).astype(np.uint8)

    depth_vis = cv2.applyColorMap(
        255 - normalized,
        cv2.COLORMAP_TURBO
    )

    depth_vis[~valid] = 0

    return cv2.resize(
        depth_vis,
        (shape[1], shape[0]),
        interpolation=cv2.INTER_NEAREST
    )


def add_depth_colorbar(img):
    h, w = img.shape[:2]

    margin = 15
    bar_height = h - 2 * margin
    bar_width = 22

    gradient = np.linspace(
        0,
        255,
        bar_height
    ).astype(np.uint8).reshape(-1, 1)

    colorbar = cv2.applyColorMap(
        gradient,
        cv2.COLORMAP_TURBO
    )

    colorbar = cv2.resize(
        colorbar,
        (bar_width, bar_height)
    )

    panel = np.full(
        (h, 110, 3),
        BACKGROUND,
        dtype=np.uint8
    )

    panel[
        margin:margin + bar_height,
        8:8 + bar_width
    ] = colorbar

    for value in np.linspace(
        DEPTH_MAX,
        DEPTH_MIN,
        5
    ):

        y = margin + int(
            (DEPTH_MAX - value) /
            (DEPTH_MAX - DEPTH_MIN) *
            (bar_height - 1)
        )

        cv2.line(
            panel,
            (30, y),
            (37, y),
            TEXT_COLOR,
            1
        )

        label = (
            f">={value:.0f} m"
            if value == DEPTH_MAX
            else f"{value:.0f} m"
        )

        cv2.putText(
            panel,
            label,
            (40, y + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            TEXT_COLOR,
            1,
            cv2.LINE_AA
        )

    return np.hstack([img, panel])


def get_depth_statistics(depth):
    valid = depth[
        np.isfinite(depth) & (depth > 0)
    ]

    if not valid.size:
        return None

    return {
        "min": float(valid.min()),
        "max": float(valid.max()),
        "mean": float(valid.mean()),
        "median": float(np.median(valid)),
        "p95": float(np.percentile(valid, 95)),
        "valid_pixels": int(valid.size),
        "total_pixels": int(depth.size),
        "above_80m": int((valid > DEPTH_MAX).sum()),
    }


def visualize_dataset(name, config):

    print("\n" + "=" * 80)
    print(f"DATASET: {name}")
    print("=" * 80)

    if not config["json"].exists():
        print(f"[ERROR] Missing JSON: {config['json']}")
        return

    data = load_json(config["json"])

    categories = {
        str(c["id"]): c["name"]
        for c in data["categories"]
    }

    annotations_by_image = defaultdict(list)

    for ann in data["annotations"]:
        annotations_by_image[
            str(ann["image_id"])
        ].append(ann)

    images = data["images"][:NUM_IMAGES]

    dst = OUTPUT / name

    folders = [
        "rgb",
        "gt_3d",
        config["depth_folder"],
        "comparison"
    ]

    for folder in folders:
        (dst / folder).mkdir(
            parents=True,
            exist_ok=True
        )

    report = []

    processed = 0
    missing_rgb = 0
    missing_depth = 0
    invalid_intrinsics = 0
    total_boxes = 0

    class_counts = defaultdict(int)

    for i, info in enumerate(images):

        image_id = str(info["id"])

        image_path = resolve_path(
            info["file_path"]
        )

        img = cv2.imread(str(image_path))

        if img is None:
            print(f"[ERROR] Missing RGB: {image_path}")
            missing_rgb += 1
            continue

        K = np.asarray(
            info.get("K", []),
            dtype=np.float64
        )

        if (
            K.shape != (3, 3)
            or not np.isfinite(K).all()
            or K[0, 0] <= 0
            or K[1, 1] <= 0
        ):
            print(f"[ERROR] Invalid K: {image_id}")
            invalid_intrinsics += 1
            continue

        h, w = img.shape[:2]

        json_w = info.get("width", w)
        json_h = info.get("height", h)

        if json_w <= 0 or json_h <= 0:
            print(f"[ERROR] Invalid image size: {image_id}")
            continue

        if (w, h) != (json_w, json_h):

            K = np.diag([
                w / json_w,
                h / json_h,
                1.0
            ]) @ K

            print(f"[WARNING] Rescaled K: {image_id}")

        filename = (
            f"{i + 1:02d}_"
            f"{image_id}_"
            f"{image_path.stem}.png"
        )

        gt_img = img.copy()

        annotations = annotations_by_image[image_id]

        gt_count = 0
        skipped_boxes = 0

        image_class_counts = defaultdict(int)

        annotations = sorted(
            annotations,
            key=lambda ann: (
                ann.get("center_cam") or [0, 0, 0]
            )[2],
            reverse=True
        )

        for ann in annotations:

            if not ann.get("valid3D", True):
                skipped_boxes += 1
                continue

            if ann.get("behind_camera", False):
                skipped_boxes += 1
                continue

            corners = ann.get("bbox3D_cam")

            if corners is None:
                skipped_boxes += 1
                continue

            category = ann.get(
                "category_name",
                categories.get(
                    str(ann.get("category_id")),
                    "other"
                )
            )

            category = str(category).lower().strip()

            color = get_class_color(category)

            center = ann.get("center_cam")

            label = category

            if center is not None and len(center) == 3:
                if np.isfinite(center[2]):
                    label += f" | Z: {center[2]:.1f} m"

            drawn = draw_box3d(
                gt_img,
                corners,
                K,
                label,
                color
            )

            if drawn:
                gt_count += 1
                class_counts[category] += 1
                image_class_counts[category] += 1

            else:
                skipped_boxes += 1

        total_boxes += gt_count

        depth_img = np.zeros_like(img)

        depth_subtitle = "Depth unavailable"
        depth_stats = None

        depth_file = info.get("depth_path")

        try:

            if not depth_file:
                raise ValueError("Missing depth_path")

            depth_path = resolve_path(depth_file)

            depth = np.load(
                depth_path,
                allow_pickle=False
            )

            depth_img = visualize_depth(
                depth,
                img.shape
            )

            depth_stats = get_depth_statistics(depth)

            if depth_stats is not None:

                depth_subtitle = (
                    f"Min: {depth_stats['min']:.2f} m | "
                    f"Max: {depth_stats['max']:.2f} m | "
                    f"Mean: {depth_stats['mean']:.2f} m"
                )

            else:

                depth_subtitle = "No valid depth values"

                depth_img = add_message(
                    depth_img,
                    "No valid depth values"
                )

        except (OSError, ValueError) as e:

            print(f"[ERROR] Depth ID {image_id}: {e}")

            depth_img = add_message(
                depth_img,
                "Depth unavailable"
            )

            missing_depth += 1

        rgb_panel = add_title(
            img,
            "Original RGB",
            f"Resolution: {w} x {h}"
        )

        gt_panel = add_title(
            gt_img,
            "Ground Truth (3D)",
            f"{gt_count} projected 3D bounding boxes"
        )

        depth_panel = add_title(
            add_depth_colorbar(depth_img),
            config["depth_model"],
            depth_subtitle
        )

        separator = np.full(
            (rgb_panel.shape[0], 10, 3),
            BACKGROUND,
            dtype=np.uint8
        )

        comparison = np.hstack([
            rgb_panel,
            separator,
            gt_panel,
            separator,
            depth_panel
        ])

        comparison = add_title(
            comparison,
            f"{name} | Image ID: {image_id}",
            f"Sample {i + 1:02d}/{len(images):02d}"
        )

        outputs = {
            "rgb": img,
            "gt_3d": gt_panel,
            config["depth_folder"]: depth_panel,
            "comparison": comparison
        }

        for folder, image in outputs.items():

            path = dst / folder / filename

            if not cv2.imwrite(str(path), image):
                print(f"[ERROR] Save failed: {path}")

        report.append({
            "image_id": image_id,
            "file_path": info["file_path"],
            "depth_path": depth_file,
            "total_annotations": len(annotations),
            "drawn_3d_boxes": gt_count,
            "skipped_3d_boxes": skipped_boxes,
            "class_counts": dict(image_class_counts),
            "depth_statistics": depth_stats
        })

        processed += 1

        print(
            f"[{name}] "
            f"{i + 1:02d}/{len(images):02d} | "
            f"ID: {image_id} | "
            f"3D GT: {gt_count} | "
            f"Skipped: {skipped_boxes} | "
            f"{depth_subtitle}"
        )

    summary = {
        "dataset": name,
        "depth_model": config["depth_model"],
        "selected_images": len(images),
        "processed_images": processed,
        "missing_rgb": missing_rgb,
        "missing_depth": missing_depth,
        "invalid_intrinsics": invalid_intrinsics,
        "total_drawn_3d_boxes": total_boxes,
        "class_counts": dict(class_counts),
        "class_colors": CLASS_COLORS,
        "depth_visualization_range": [
            DEPTH_MIN,
            DEPTH_MAX
        ],
        "images": report
    }

    with open(
        dst / "report.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            indent=4
        )

    print("\nSUMMARY")
    print("-" * 80)

    print(f"Dataset            : {name}")
    print(f"Selected           : {len(images)}")
    print(f"Processed          : {processed}")
    print(f"3D GT boxes        : {total_boxes}")
    print(f"Missing RGB        : {missing_rgb}")
    print(f"Missing Depth      : {missing_depth}")
    print(f"Invalid Intrinsics : {invalid_intrinsics}")
    print(f"Output             : {dst}")

    print()
    print("CLASS DISTRIBUTION")
    print("-" * 80)

    for category, count in sorted(
        class_counts.items(),
        key=lambda item: item[1],
        reverse=True
    ):

        print(f"{category:<20}: {count}")


if __name__ == "__main__":

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    for name, config in DATASETS.items():
        visualize_dataset(name, config)

    print("\n" + "=" * 80)
    print("Visualization completed.")
    print("=" * 80)