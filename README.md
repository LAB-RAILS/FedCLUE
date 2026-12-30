# FedCLUE

**Unimodal Evidence for Fine-Grained Disambiguation in Federated Cross-Modal Retrieval**

FedCLUE learns a query editor from paired clients. Image-only, text-only and paired clients contribute category statistics to a shared prototype bank. Agreement on fine categories helps rerank closely scored candidates.

## Run

Use Python 3.10+ with NumPy and PyTorch. The script simulates federation in one process and uses CUDA when available.

```bash
python3 -m pip install numpy "torch>=2.2"
python3 fedclue.py features.npz --seed 13 --save fedclue.pt
```

Prepare `features.npz` as described below or try the example first. Use a new path for each checkpoint or omit `--save`. The script reports bidirectional mAP@100 and mAP@200 in percent, the calibration pair count and the fitted weight. If no pairs qualify, it warns and uses the editor alone.

<details>
<summary>Run training and inference on synthetic data</summary>

Run the two blocks from the repository root to check the pipeline.

```bash
python3 - <<'PY'
import numpy as np
rng = np.random.default_rng(13)
labels = np.eye(8)[np.arange(800) % 8]
anchors = rng.normal(size=(12, 32))
anchors /= np.linalg.norm(anchors, axis=1, keepdims=True)
def view():
    return labels @ anchors[:8] + rng.normal(0, 0.35, (800, 32))
np.savez("toy.npz", image=view(), text=view(), labels=labels,
         parents=np.repeat(["A", "B", "C", "D"], 2), anchors=anchors)
PY
python3 fedclue.py toy.npz --query 100 --train 560 --device cpu --save toy.pt
```

Reload the checkpoint and retrieve the top five text matches for one image.

```bash
python3 - <<'PY'
import numpy as np
from fedclue import FedCLUE, load_cache
model = FedCLUE.load("toy.pt")
views, _, _, _ = load_cache("toy.npz", "cpu")
order = np.random.default_rng(13).permutation(views.shape[1])
query, gallery = order[:1], order[100:]
ranks = model(views[0, query], views[1, gallery], m=0)
print(gallery[ranks[0, :5].numpy()])
PY
```

</details>

## Input

Cache frozen `openai/clip-vit-base-patch32` features in a NumPy `.npz` file with aligned image, text and label rows. Datasets and weights are not included.

| Key | Shape | Contents |
| --- | --- | --- |
| `image`, `text` | N × D each | L2-normalized embeddings stored as float16 |
| `labels` | N × C | Binary fine-category indicators |
| `parents` | C | Parent names in label-column order, stored as a NumPy string array |
| `anchors` | (C + P) × D | Leaf name embeddings followed by distinct parent embeddings in first-occurrence order |

For each node, replace underscores with spaces. Encode `a photo of {name}.`, `an image containing {name}.` and `{name}`. Average the three individually L2-normalized embeddings and store the float32 mean without renormalizing it.

<details>
<summary>Benchmark preprocessing and parent labels</summary>

Sort rows lexicographically by string ID before the seeded split. Preserve the original label-column order.

- **MIRFLICKR-25K** uses the numeric image ID as a string. Keep labeled images with nonempty tags and join their tags with spaces.
- **NUS-WIDE** uses the zero-based row number in `ImageList.txt` as a string. Pair labeled images with Flickr tags. Keep the concept order from the original `used_label.txt` (not included).
- **MS COCO** uses the image ID as a string. Combine train2017 and val2017, take the caption with the smallest annotation ID per image and use the official supercategories.
- **FashionVC** uses the original item ID string, product title and unambiguous category paths in the HiCHNet taxonomy.

The following parent indices match the cached label columns in the experiments. For MIRFLICKR-25K, use sorted annotation filenames excluding `_r1` files. If labels are reordered, apply the same permutation to their parents.

```python
groups = ["animal", "person", "transportation", "sky and lighting",
          "land and plant life", "food", "built environment", "water and coastal scenery"]
mir = [0, 1, 0, 2, 3, 0, 1, 4, 5, 6, 7, 1, 3, 1, 4, 1, 7, 7, 3, 6, 3, 2, 4, 7]
nus = [0, 7, 6, 3, 4, 4, 7, 4, 7, 1, 4, 3, 6, 4, 3, 3, 3, 4, 2, 7, 6]
parents = [groups[i] for i in mir]  # Use nus for NUS-WIDE.
```

</details>

## Paper settings

Run seeds 13, 17 and 21 separately. The split holds out `--query` items and trains on the first `--train` labeled items in the shuffled gallery.

- The split assigns training rows to ten clients by their rarest positive label with Dirichlet concentration 0.3. Clients 4 and 8 see only images, 3 and 9 see only text, and the other six are paired. Clients 1, 4 and 7 see parent labels only. IDs start at zero.
- The editor trains for 12 rounds. For the next 88 rounds, fine-labeled paired clients exclude up to 20% of local rows from scalar fitting and mine close pairs in bands of width 0.01. Coarse-labeled paired clients reuse triplets with absolute base margins below 0.01.
- Inference multiplies the fitted weight by 4 and reranks CLIP's top 200 within bands of width 0.08. The script uses the selected defaults without repeating the validation sweep.

## Inference

Call `model(queries, gallery, m)` with nonempty, L2-normalized float32 tensors of shapes `[Q,D]` and `[G,D]` on the model device. Use `m=0` for image-to-text or `m=1` for text-to-image. The output contains zero-based gallery indices of shape `[Q, min(200,G)]`.

## License

The original FedCLUE code and documentation are available under the [MIT License](LICENSE). Third-party datasets and pretrained models remain subject to their respective terms.
