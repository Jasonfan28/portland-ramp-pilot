#07 Zero-Shot Segment
#runs every crop through a Mask2Former model trained on Mapillary Vistas
#(which already has 'Curb Cut', 'Curb' and 'Sidewalk' classes) and records the
#share of pixels in each class we care about. no training on Portland data
#
#it picks up where it left off: crops already in data/seg_fractions.csv are skipped
#
#options:
#--limit N       only do N crops this run
#--per-corner K  only the best K photos per corner (default 4)
#--from-index    only the crops listed in data/crops_index.csv (e.g. after a --sample run)
#--batch N       batch size (default 16 on GPU, 4 on CPU)
#--overlays N    save N color overlays to outputs/overlays to check by eye
#
#output: data/seg_fractions.csv

# %%
import argparse
import time

import numpy as np
import pandas as pd
import torch
from common import DATA, OUT
from PIL import Image
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

# %%
#settings
MODEL_ID = "facebook/mask2former-swin-large-mapillary-vistas-semantic"
INPUT_SIZE = 512
CPU_BATCH = 4
SEG_CSV = DATA / "seg_fractions.csv"

#output column -> Vistas class names that go into it
GROUPS = {
    "curb_cut": ["Curb Cut"],
    "curb": ["Curb"],
    "sidewalk": ["Sidewalk", "Pedestrian Area"],
    "crosswalk": ["Crosswalk - Plain", "Lane Marking - Crosswalk"],
    "road": ["Road"],
    "terrain": ["Terrain"],
    "vegetation": ["Vegetation"],
    "vehicle": ["Car", "Caravan", "Truck", "Bus", "Trailer", "Car Mount", "Ego Vehicle"],
}

# %%
#command line options (see the top of the file)
ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--per-corner", type=int, default=4, help="only the best K images per corner")
ap.add_argument(
    "--from-index",
    action="store_true",
    help="use data/crops_index.csv instead of every crop on disk",
)
ap.add_argument("--batch", type=int, default=0, help="batch size (default 16 on GPU, 4 on CPU)")
ap.add_argument("--overlays", type=int, default=0, help="save N color overlays to outputs/overlays")
args, _ = ap.parse_known_args()

# %%
#GPU if there is one
torch.set_num_threads(max(1, torch.get_num_threads()))
device = "cuda" if torch.cuda.is_available() else "cpu"

if args.batch:
    batch_size = args.batch
elif device == "cuda":
    batch_size = 16
else:
    batch_size = CPU_BATCH

print("device", device, " batch", batch_size)

# %%
#loading the model (downloads it the first time)
proc = AutoImageProcessor.from_pretrained(MODEL_ID)
model = Mask2FormerForUniversalSegmentation.from_pretrained(MODEL_ID, use_safetensors=True)
model = model.eval().to(device)

# %%
#finding the model's class numbers for each group
name_to_id = {}
for k, v in model.config.id2label.items():
    name_to_id[v] = int(k)

group_ids = {}
for g, names in GROUPS.items():
    group_ids[g] = []
    for n in names:
        if n in name_to_id:
            group_ids[g].append(name_to_id[n])

print(group_ids)

# %%
#list of crops to run
if args.from_index:
    #only the crops from the last step 5 run (e.g. a --sample run)
    idx = pd.read_csv(DATA / "crops_index.csv")
    idx = idx[["corner_id", "image_id", "crop_path"]]
else:
    #every crop on disk, so this can run while step 5 is still downloading
    files = sorted((DATA / "crops").glob("*__*.jpg"))

    corner_ids = []
    image_ids = []
    crop_paths = []
    for f in files:
        corner_id, image_id = f.stem.split("__")
        corner_ids.append(corner_id)
        image_ids.append(int(image_id))
        crop_paths.append(f"crops/{f.name}")

    idx = pd.DataFrame({"corner_id": corner_ids, "image_id": image_ids, "crop_path": crop_paths})

print("crops", len(idx))

# %%
#ranking photos within each corner by their step 4 score
sc = pd.read_csv(DATA / "image_candidates.csv")
sc = sc[["corner_id", "image_id", "score"]]

idx = idx.merge(sc, on=["corner_id", "image_id"], how="left")
idx["rank"] = idx.groupby("corner_id")["score"].rank(ascending=False, method="first")

#keeping the best K per corner
idx = idx[idx["rank"] <= args.per_corner]

#doing every corner's #1 photo before any #2, so a partial run still covers every corner
idx = idx.sort_values(["rank", "corner_id"])

# %%
#skipping crops that are already done
if SEG_CSV.exists():
    done = set(pd.read_csv(SEG_CSV)["crop_path"])
else:
    done = set()

todo = idx[~idx["crop_path"].isin(done)]

if args.limit:
    todo = todo.head(args.limit)

print(len(done), "already done,", len(todo), "to go")

# %%
#colors for the overlay pictures: random for most classes, bright for the ones we care about
over_dir = OUT / "overlays"
if args.overlays:
    over_dir.mkdir(exist_ok=True)

rng = np.random.default_rng(0)
palette = rng.integers(0, 255, size=(len(model.config.id2label), 3), dtype=np.uint8)
palette[group_ids["curb_cut"]] = (255, 0, 255)  #magenta
palette[group_ids["curb"]] = (255, 200, 0)  #yellow
palette[group_ids["sidewalk"]] = (0, 200, 255)  #light blue

# %%
#running the model in batches, saving after every batch
todo_rows = list(todo.itertuples())
n_over = 0  #overlays saved so far
t0 = time.time()

for start in range(0, len(todo_rows), batch_size):
    batch = todo_rows[start : start + batch_size]

    #loading the crops
    imgs = []
    for r in batch:
        img = Image.open(DATA / r.crop_path).convert("RGB").resize((INPUT_SIZE, INPUT_SIZE))
        imgs.append(img)

    #preparing them for the model
    inputs = proc(
        images=imgs,
        size={"height": INPUT_SIZE, "width": INPUT_SIZE},
        return_tensors="pt",
    )
    model_inputs = {}
    for k, v in inputs.items():
        if hasattr(v, "to"):
            model_inputs[k] = v.to(device)

    #running the model (half precision on GPU for speed)
    with (
        torch.inference_mode(),
        torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"),
    ):
        out = model(**model_inputs)
    out.class_queries_logits = out.class_queries_logits.float().cpu()
    out.masks_queries_logits = out.masks_queries_logits.float().cpu()

    #one class number per pixel
    segs = proc.post_process_semantic_segmentation(
        out, target_sizes=[(INPUT_SIZE, INPUT_SIZE)] * len(imgs)
    )

    #share of pixels in each group for each crop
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

        #curb cut in the bottom 60% of the crop, where the corner should be
        bottom = seg[int(0.4 * INPUT_SIZE) :]
        rec["curb_cut_low"] = round(float(np.isin(bottom, group_ids["curb_cut"]).mean()), 5)

        recs.append(rec)

        #saving an overlay picture: photo on the left, classes on the right
        if n_over < args.overlays:
            photo = np.asarray(img)
            blend = (0.55 * photo + 0.45 * palette[seg]).astype(np.uint8)
            Image.fromarray(np.hstack([photo, blend])).save(
                over_dir / f"{r.corner_id}__{r.image_id}.jpg"
            )
            n_over += 1

    #adding this batch to the csv
    pd.DataFrame(recs).to_csv(SEG_CSV, mode="a", header=not SEG_CSV.exists(), index=False)

    #progress about every 100 crops
    n = start + len(batch)
    if n % 100 < batch_size or n == len(todo_rows):
        rate = n / (time.time() - t0)
        mins_left = (len(todo_rows) - n) / rate / 60
        print(f"{n}/{len(todo_rows)}  {rate:.2f} img/s  ~{mins_left:.0f} min left", flush=True)
