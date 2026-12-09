import json
import os

datasets = ["KITTI", "SUNRGBD", "ARKitScenes", "Objectron", "nuScenes", "Hypersim", "Cityscapes3D"]

for dataset in datasets:
    with open(f"datasets/Omni3D_unidepth/{dataset}_test.json") as f:
        data = json.load(f)

    missing = [
        img["file_path"]
        for img in data["images"]
        if not os.path.isfile(os.path.join("datasets", img["file_path"]))
    ]

    print()
    print(f"Dataset: {dataset}")
    print(f"Total: {len(data['images'])}")
    print(f"Existing: {len(data['images']) - len(missing)}")
    # print(f"Missing: {len(missing)}")
    # print(f"Missing examples: {missing[:5]}")