# CheckPark: access control by license plate recognition

Prototype that decides whether a car may enter, from a photo of its license plate.
Internship project at Algérie Télécom.
Author: Djebari Abdelhamid, National Polytechnic School of Algiers (Industrial Engineering, Data Science and AI).

## Pipeline

```
photo -> plate detection (YOLO11n) -> crop -> reading (CNN + BiLSTM + CTC) -> text
      -> exact match in a SQLite database -> AUTHORIZED / NOT AUTHORIZED / MANUAL CHECK
```

Decision rule:
- The text must have 9 to 11 digits. Otherwise the result is MANUAL CHECK (a human decides).
- Otherwise the text is compared to the database by exact match only.
  Approximate matching was deliberately not used: it could let a wrong car in.

## Data

License Plates of Algeria Dataset (sample from GitHub, author mouadb0101).

| Part | Content | Size |
|---|---|---|
| Detector | car photos + box labels | 2381 images |
| Recognition | cropped plates, text in the file name | 1740 train, 163 validation, 239 test |

Detector split: random 80/20 with seed 42 (1904 train, 477 validation).

## Results

### 1. Plate detection (YOLO11n, fine-tuned 30 epochs, image size 640, batch 16, Colab T4, about 21 minutes)

On the 477 validation images:

| Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|
| 0.994 | 0.984 | 0.99 | 0.826 |

### 2. Plate reading

Baseline: EasyOCR (digits only), measured on the 163 validation crops.

| Version | Exactly right |
|---|---|
| enlarge x3 + grayscale | 33.7% (55 of 163) |
| + pieces sorted left to right | 37.4% (61 of 163) |

Own reader: small CNN + BiLSTM trained with CTC loss on the 1740 training crops (model file 3.45 MB).

| Set | All crops | Only plates whose text is not in train |
|---|---|---|
| Validation | 96.9% (158 of 163) | 96.8% (90 of 93) |
| Test | 91.6% (219 of 239) | **90.5% (182 of 201)** |

The test number on new plates (90.5%) is the one to retain: the model was selected using the validation set.

### 3. Decision on test crops (simulated authorized list)

| | Admitted | Refused | Manual check |
|---|---|---|---|
| 37 authorized crops (30 unique plates) | 34 | 3 | 0 |
| 202 unauthorized crops | **0** | 199 | 3 |

No unauthorized plate was admitted in 202 attempts.

### 4. Test on photos taken outside the dataset

5 cars photographed outside the dataset (photos are not included in this repository because they show real plates).

| Plates | Cars | Result |
|---|---|---|
| Algerian plates (digits only) | 3 | plate detected on 3 of 3; text read exactly right on 3 of 3 |
| Foreign plates with letters (France, UK ) | 2 | plate detected on 2 of 2; the reader cannot output letters, it returned 7 and 8 digits, so the system answered MANUAL CHECK for both, as designed |

The demo also showed the three decisions: AUTHORIZED and NOT AUTHORIZED (same car, with and without its plate in the authorized list) and MANUAL CHECK. The result pictures in `results` have the plates covered.
Only 3 Algerian cars is a very small sample: it shows the pipeline works, it is not an accuracy measurement.

## Problems found and how they were handled

| Problem | Handling |
|---|---|
| Ready-made OCR reached only 33.7% to 37.4% (extra, missing or swapped digits) | trained our own reader on the dataset's crops |
| Same plate texts in several splits: 70 of the 163 validation plates and 38 of the 216 test plates also appear in train | measured separately on new plates only |
| File extensions in capitals (`.JPG`) skipped on Linux | extensions compared in lowercase |
| Some file names are not plain plate numbers (`_1`, `_2`, `(2)` suffixes, 9-digit names, at least two suspicious names) | name cleaned at the first `_` or space |
| Plates with letters | reader supports digits only: sent to MANUAL CHECK |

## Limits

- The authorized list is simulated.
- Validation and test images are similar to training images (random split, some near-duplicates, same sources). Performance with a real gate camera is not measured.
- The reader supports digits only.
- Only 5 cars (3 Algerian, 2 foreign) were tested outside the dataset.
- Detector and reader were evaluated separately; there is no automatic end-to-end accuracy on full photos.

## Next steps

- Test with a real gate camera, at night and in rain.
- Retrain the reader with new plates, including letters.
- Split data by plate text to remove leakage.
- Add an API and a manual-review interface.

## Files

```
models/best.pt        plate detector (YOLO11n)
models/reader_v1.pt   plate reader (CNN + BiLSTM + CTC)
notebooks/            data exploration, YOLO conversion, training and demo (Colab)
results/plates_v1/    detector training curves, confusion matrix, validation predictions
```

## Dataset citation

Bensouilah, M., Zennir, M. N., Taffar, M. (2021). An ALPR System-based Deep Networks for the Detection and Recognition. ICPRAM, pp. 204-211.

## Acknowledgements

Code and explanations were developed with the help of an AI assistant (Claude, Anthropic).
All results above were run and checked by the author.
