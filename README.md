# SmartPark-AI

Upload a JPG or PNG photo of a parking lot to estimate how many spaces are free or occupied. The Streamlit dashboard lets you download the annotated image and a CSV report.

YOLO11n-OBB locates parking spaces. OpenCV transforms each rotated region into a rectangular crop, then a convolutional neural network classifies occupancy.

## Run locally on Windows

The original environment used Python 3.14. The two V3 models and an ACPDS specialist are included.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\run_smartpark.bat
```

Open http://localhost:8502 and select **Parking Analysis**.

## Evaluation and training

The dashboard reads saved metrics and plots from `results/`. Detection and classification were evaluated separately on PKLot and ACPDS. A missed space never reaches the classifier, so classifier accuracy alone cannot predict the accuracy of the final count. Camera angle, lighting and unfamiliar layouts can affect results.

The preparation, training and evaluation scripts are in `src/`. Retraining requires separate datasets under `dataset/` and may require earlier checkpoints. These are excluded from this repository.

### ACPDS refinement

The original 640-pixel pass handles confident scenes unchanged. For ambiguous scenes with at least five initial detections, the app combines the original detector at two scales with a fine-tuned YOLO11n-OBB model. It ranks overlapping detections by cross-view support and limits changes to the initial count. The occupancy CNN is unchanged.

To reproduce fine-tuning, prepare the ACPDS splits and run python src/train_acpds_specialist.py from the repository root. Use the best validation checkpoint from the new run. The four-epoch run used 231 training images and 35 validation images. The original V3 benchmark files describe the individual models.

On 27 previously examined ACPDS photos, mean absolute count error fell from 10.56 to 9.96. Aggregate shortages fell from 221 to 213 and excesses from 64 to 56. More photos were undercounted (16 versus 13). These results are exploratory because the photos were inspected while refining the rules. All 100 PKLot test photos retained identical detection coordinates and confidence scores.
