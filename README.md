# SmartPark-AI

Upload a JPG or PNG photo of a parking lot to estimate how many spaces are free or occupied. The Streamlit dashboard lets you download the annotated image and a CSV report.

YOLO11n-OBB locates parking spaces. OpenCV transforms each rotated region into a rectangular crop, then a convolutional neural network classifies occupancy.

## Run locally on Windows

The original environment used Python 3.14. Both trained V3 models are included.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\run_smartpark.bat
```

Open http://localhost:8502 and select **Parking Analysis**.

## Evaluation and training

The dashboard reads saved metrics and plots from `results/`. Detection and classification were evaluated separately on PKLot and ACPDS. A missed space never reaches the classifier, so classifier accuracy alone cannot predict the accuracy of the final count. Camera angle, lighting and unfamiliar layouts can affect results.

The preparation, training and evaluation scripts are in `src/`. Retraining requires separate datasets under `dataset/` and may require earlier checkpoints. These are excluded from this repository.
