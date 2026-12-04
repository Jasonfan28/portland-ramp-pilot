"""Step 7: zero-shot baseline. Segment every crop with a Mask2Former model trained on
Mapillary Vistas (which has 'Curb Cut', 'Curb' and 'Sidewalk' classes) and record the
share of pixels in each class of interest. No training on Portland data.

Resumable: rows already in data/seg_fractions.csv are skipped.
Usage: python 07_zero_shot_segment.py [--limit N] [--overlays N]
"""

import argparse
import time

import numpy as np
import pandas as pd
import torch
from common import DATA, OUT
from PIL import Image
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

MODEL_ID = "facebook/mask2former-swin-large-mapillary-vistas-semantic"
INPUT_SIZE = 512
BATCH = 4
GROUPS = {  # output column -> Vistas class names
    "curb_cut": ["Curb Cut"],
    "curb": ["Curb"],
    "sidewalk": ["Sidewalk", "Pedestrian Area"],
    "crosswalk": ["Crosswalk - Plain", "Lane Marking - Crosswalk"],
    "road": ["Road"],
    "terrain": ["Terrain"],
    "vegetation": ["Vegetation"],
    "vehicle": [
        "Car",
        "Caravan",
        "Truck",
        "Bus",
        "Trailer",
        "Car Mount",
        "Ego Vehicle",
    ],
}
SEG_CSV = DATA / "seg_fractions.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--per-corner", type=int, default=4, help="only the best K images per corner"
    )
    ap.add_argument(
        "--from-index",
        action="store_true",
        help="use data/crops_index.csv instead of every crop on disk",
    )
    ap.add_argument(
        "--batch", type=int, default=0, help="batch size (default 16 on GPU, 4 on CPU)"
    )
    ap.add_argument(
        "--overlays",
        type=int,
        default=0,
        help="save N color overlays to outputs/overlays",
    )
    args = ap.parse_args()

    torch.set_num_threads(max(1, torch.get_num_threads()))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = args.batch or (16 if device == "cuda" else BATCH)
    print(f"device: {device}  batch: {batch_size}")
    proc = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = (
        Mask2FormerForUniversalSegmentation.from_pretrained(
            MODEL_ID, use_safetensors=True
        )
        .eval()
        .to(device)
    )
    name_to_id = {v: int(k) for k, v in model.config.id2label.items()}
    group_ids = {
        g: [name_to_id[n] for n in names if n in name_to_id]
        for g, names in GROUPS.items()
    }

    if args.from_index:
        # only the crops listed by the last step-5 run (e.g. a --sample run)
        idx = pd.read_csv(DATA / "crops_index.csv")[
            ["corner_id", "image_id", "crop_path"]
        ]
    else:
        # every crop on disk, so this can run while step 5 is still downloading
        files = sorted((DATA / "crops").glob("*__*.jpg"))
        idx = pd.DataFrame(
            {
                "corner_id": [f.stem.split("__")[0] for f in files],
                "image_id": [int(f.stem.split("__")[1]) for f in files],
                "crop_path": [f"crops/{f.name}" for f in files],
            }
        )
    # rank images within each corner by selection score, then process rank 1 for every
    # corner before any rank 2, so a partial run still covers every corner
    sc = pd.read_csv(DATA / "image_candidates.csv")[["corner_id", "image_id", "score"]]
    idx = idx.merge(sc, on=["corner_id", "image_id"], how="left")
    idx["rank"] = idx.groupby("corner_id")["score"].rank(
        ascending=False, method="first"
    )
    idx = idx[idx["rank"] <= args.per_corner].sort_values(["rank", "corner_id"])
    done = set(pd.read_csv(SEG_CSV)["crop_path"]) if SEG_CSV.exists() else set()
    todo = idx[~idx["crop_path"].isin(done)]
    if args.limit:
        todo = todo.head(args.limit)
    print(f"{len(done)} already done, {len(todo)} to go")

    over_dir = OUT / "overlays"
    if args.overlays:
        over_dir.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    palette = rng.integers(0, 255, size=(len(model.config.id2label), 3), dtype=np.uint8)
    for g, color in zip(
        ["curb_cut", "curb", "sidewalk"], [(255, 0, 255), (255, 200, 0), (0, 200, 255)]
    ):
        for cid in group_ids[g]:
            palette[cid] = color

    n_over, t0 = 0, time.time()
    rows_iter = list(todo.itertuples())
    for start in range(0, len(rows_iter), batch_size):
        batch = rows_iter[start : start + batch_size]
        imgs = [
            Image.open(DATA / r.crop_path)
            .convert("RGB")
            .resize((INPUT_SIZE, INPUT_SIZE))
            for r in batch
        ]
        inputs = proc(
            images=imgs,
            size={"height": INPUT_SIZE, "width": INPUT_SIZE},
            return_tensors="pt",
        )
        inputs = {k: v.to(device) for k, v in inputs.items() if hasattr(v, "to")}
        with (
            torch.inference_mode(),
            torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"),
        ):
            out = model(**inputs)
        out.class_queries_logits = out.class_queries_logits.float().cpu()
        out.masks_queries_logits = out.masks_queries_logits.float().cpu()
        segs = proc.post_process_semantic_segmentation(
            out, target_sizes=[(INPUT_SIZE, INPUT_SIZE)] * len(imgs)
        )
        recs = []
        for r, img, seg in zip(batch, imgs, segs):
            seg = seg.numpy()
            rec = {
                "corner_id": r.corner_id,
                "image_id": r.image_id,
                "crop_path": r.crop_path,
            }
            for g, ids in group_ids.items():
                rec[g] = round(float(np.isin(seg, ids).mean()), 5)
            # curb cut in the lower 60% of the crop, where the corner should be
            rec["curb_cut_low"] = round(
                float(
                    np.isin(seg[int(0.4 * INPUT_SIZE) :], group_ids["curb_cut"]).mean()
                ),
                5,
            )
            recs.append(rec)
            if n_over < args.overlays:
                blend = (0.55 * np.asarray(img) + 0.45 * palette[seg]).astype(np.uint8)
                Image.fromarray(np.hstack([np.asarray(img), blend])).save(
                    over_dir / f"{r.corner_id}__{r.image_id}.jpg"
                )
                n_over += 1
        pd.DataFrame(recs).to_csv(
            SEG_CSV, mode="a", header=not SEG_CSV.exists(), index=False
        )
        n = start + len(batch)
        if n % 100 < batch_size or n == len(rows_iter):
            rate = n / (time.time() - t0)
            print(
                f"{n}/{len(rows_iter)}  {rate:.2f} img/s  ~{(len(rows_iter) - n) / rate / 60:.0f} min left",
                flush=True,
            )


if __name__ == "__main__":
    main()
