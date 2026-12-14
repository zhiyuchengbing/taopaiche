# taopaiche · Comparing vehicle images

[中文服务说明及变更记录](README.md)

This repository compares pairs of vehicle images. The service combines front and rear similarity scores with character readings from the rear view. A single uncertain character can change a string without providing enough evidence to conclude that two vehicles differ.

Start with the [character reader](data_chuli/demo/demo/Siamese-pytorch-master/plate_char_det/char_reader.py) to see how this uncertainty is handled. The [Flask service](data_chuli/demo/demo/Siamese-pytorch-master/my_predict_gui_new.py) combines multiple signals. The example below runs just the sequence comparison, so it needs no images, model weights, database or external service.

## Run a synthetic comparison

From the repository root, open a fresh Python 3 environment and run the following commands. NumPy and OpenCV are imported by the reader module even for text-only comparisons.

```sh
python -m pip install numpy opencv-python-headless
cd data_chuli/demo/demo/Siamese-pytorch-master/plate_char_det
python
```

Paste this into the Python prompt. Each input item pairs a character with the confidence assigned by a hypothetical classifier.

```python
from char_reader import GUA_CONF_LINE, compare, fmt_seq

ref = [(c, 0.99) for c in "ABCD"]
same = ref.copy()
uncertain = ref[:3] + [("X", 0.60)]
one_change = ref[:3] + [("X", 0.99)]
three_changes = [(c, 0.99) for c in "AXYZ"]

for sample in (same, uncertain, one_change, three_changes, []):
    result = compare(ref, sample, GUA_CONF_LINE)
    shown = fmt_seq(sample, GUA_CONF_LINE) or "(empty)"
    print(shown, result["verdict"], result["R"], result["M"], result["U"])

```

Expected output at the trailer threshold of 0.85

```text
ABCD 一致 4 0 0
ABC 无法判断 3 0 1
ABCX 无法判断 4 1 0
AXYZ 不一致 4 3 0
(empty) 作废 0 0 0
```

## Read the results

The reader aligns the two sequences using edit distance. **R** counts aligned pairs where both characters meet the confidence threshold. **M** counts mismatches among those reliable pairs. **U** counts gaps and low-confidence pairs.

In the second row, the display hides the low-confidence X. The comparison still sees that position and counts it as unknown. In the third row, X is reliable, but one mismatch alone leaves the comparison undecided.

| Condition, evaluated in order | Sequence verdict |
| --- | --- |
| Either input is empty | 作废 · unusable input |
| Fewer than four reliable pairs | 无法判断 · inconclusive |
| Three or more reliable mismatches | 不一致 · different |
| No reliable mismatches | 一致 · consistent |
| One or two reliable mismatches | 无法判断 · inconclusive |

These verdicts apply only to character sequences. They cannot establish vehicle identity on their own. Running the image pipeline also requires compatible local model weights and deployment-specific path configuration.

## Selected changes

- [2026-06-07](https://github.com/zhiyuchengbing/taopaiche/commit/66c7f24c12f9515ac162a2639ab14cdf9434f81f) — Adjusted how the pipeline handles lighting differences in front and rear views.
- [2026-08-16](https://github.com/zhiyuchengbing/taopaiche/commit/ed09da31b9478caa02853cf6c27de1f0e0c809fa) — Suppressed overlapping detections across classes and filtered low-confidence characters in displayed readings.
- [2026-08-19](https://github.com/zhiyuchengbing/taopaiche/commit/d8a2ac8661a19042652847c337933e1e3324e161) — Updated the character models and front-view review prompt.

If you report an unexpected comparison, include the revision, confidence threshold, synthetic input pairs and expected and actual verdicts. Please omit real registration numbers, vehicle images and deployment details.
