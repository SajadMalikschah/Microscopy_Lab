# Microscopy Lab: TB bacilli detection in Ziehl–Neelsen sputum smears

A Jupyter notebook that finds and counts tuberculosis bacilli in Ziehl–Neelsen (ZN) stained sputum smear microscope images. Pick an image, see every detected bacillus boxed and numbered, and save the result as a picture and a table.

> **For research and teaching only. This is not a medical device.** Do not use its counts to diagnose or rule out tuberculosis.

## How it works

1. **Find candidates.** A loose colour threshold picks out purple objects. It catches about 97% of the bacilli that experts marked, along with a lot of debris.
2. **Classify candidates.** A trained gradient-boosting model looks at 34 shape and colour measurements and keeps the objects that look like bacilli.
3. **Merge pieces.** Detections within 8 pixels of each other count as one bacillus.

The program also checks whether each image's background looks like the training images. If it doesn't, the count is marked **unreliable**.

## Results

Tested on 268 test images with 2,668 bacilli marked by experts. Each expert box can be matched by only one detection.

| | Hand-tuned rules | Classifier |
|---|---|---|
| F1 score | 0.60 | **0.72** |
| Precision (detections that are correct) | 52% | **80%** |
| Recall (expert bacilli found) | 71% | 66% |
| Average count error per image | 4.78 | **2.51** |

Some real bacilli have no expert box, so the true precision may be higher.

**Limitation:** the detector works on images where bacilli are blue-violet on a yellow-green background, like most of the training set. It misses nearly everything in magenta-on-pale or magenta-on-blue images. Those images are flagged as unreliable, and for them a count of 0 does **not** mean there are no bacilli.

## Getting started

You need Python 3.11 or newer (tested with 3.14). Install the packages inside a **virtual environment** (a private package folder for this project). On Ubuntu and other recent Linux systems this is required: installing with `pip` outside one fails with an `externally-managed-environment` error.

Download or clone this repository, open a terminal in the project folder, and follow the steps for your system.

### Ubuntu / Linux / macOS

```bash
# Ubuntu only, once: install the venv tool
sudo apt install python3-venv

# Create the virtual environment (once) and switch it on
python3 -m venv .venv
source .venv/bin/activate

# Install the packages (once)
pip install -r requirements.txt

# Start Jupyter
jupyter lab
```

### Windows (PowerShell)

```powershell
# Create the virtual environment (once) and switch it on
python -m venv .venv
.venv\Scripts\Activate.ps1

# Install the packages (once)
pip install -r requirements.txt

# Start Jupyter
jupyter lab
```

If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then try again.

### Every time after that

Open a terminal in the project folder, switch the environment on again (`source .venv/bin/activate` on Linux/macOS, `.venv\Scripts\Activate.ps1` on Windows), then run `jupyter lab`. Your prompt shows `(.venv)` while it is on.

### Run the notebook

In Jupyter, open `code.ipynb` and run all cells: **Kernel → Restart Kernel and Run All Cells**. Jupyter must be started from the activated environment, or the notebook won't find the packages.

To analyze your own images, put them (`.jpg`, `.png`, `.tif` or `.tiff`) in `Original_Images/` and run the notebook again.

## Using the notebook

- **Pick an image** from the dropdown, or open the gallery and click a picture. The detected bacilli appear immediately.
- **Click "Save result"** to save the current image. Each save creates a new folder `Results/<date_time>_<image>/` containing:
  - `<image>_boxes.png`: the image with the boxes drawn on it
  - `<image>_bacilli.csv`: one row per bacillus, with its size and position in pixels
- `Results/summary.csv` lists every save. Don't use a count where `count_reliable` is `False`.

## Project layout

```
MicroscopyLab/
├── code.ipynb                    the program
├── requirements.txt              packages to install
├── Python_Code/
│   ├── bacillus_detector.py      detection code
│   ├── bacillus_model.joblib     trained model
│   ├── bacillus_model_info.json  model settings and scores
│   ├── train_detector.py         retrains the model
│   └── excluded_images.json      duplicate images left out of training
├── Datasets/ZN_Sputum/           training images and expert labels
├── Original_Images/              sample images to analyze
└── Results/                      saved results
```

## Retraining the model

Run these from the project folder with the virtual environment switched on, in order:

```
python Python_Code/train_detector.py dedupe
python Python_Code/train_detector.py extract train
python Python_Code/train_detector.py extract val
python Python_Code/train_detector.py train
python Python_Code/train_detector.py reference
python Python_Code/train_detector.py final
```

The model must be used with **scikit-learn 1.9.1**, the version it was trained with. If you retrain with another version, update `requirements.txt` to match.

## Security note

`bacillus_model.joblib` is a Python pickle file, and loading a pickle can run code. The notebook only loads the model in this repository. Don't replace it with a model file from a source you don't trust.

## Data credits

**ZN sputum dataset** (`Datasets/ZN_Sputum/` and the `sputum_*` images in `Original_Images/`)
Yuniarti H., Fatichah C., Sigit R., Arifin S., da Costa E. (2026). *A Comprehensive Raw Dataset of Ziehl-Neelsen Stained Sputum Smear Microscopy Images for Mycobacterium Tuberculosis Detection.* Mendeley Data. [doi:10.17632/34gymtj5yc](https://doi.org/10.17632/34gymtj5yc)
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Included unchanged.
Described in: *Data in Brief* 67:112908 (2026), [doi:10.1016/j.dib.2026.112908](https://doi.org/10.1016/j.dib.2026.112908).

**Phone-camera TB images** (the `tuberculosis-phone-*` images in `Original_Images/`)
Quinn J., Nakasi R., Mugagga P.K.B., Byanyima P., Lubega W., Andama A. (2016). *Microscopy dataset*, Makerere University AI Lab, Uganda.
Released under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) (public domain).

## License

The code in this repository is released under the [MIT License](LICENSE). The images keep their own licenses, listed above.
