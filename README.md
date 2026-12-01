# Mind Charge (Local Setup)

## 1. Install dependencies
```
python -m pip install -r backend/requirements.txt
```

## 2. Ensure Kaggle API token exists
Place your Kaggle token at:
```
C:\Users\<you>\.kaggle\kaggle.json
```

## 3. Download dataset
```
kaggle datasets download -d wanghaohan/confused-eeg -p data\raw\confused --unzip
```

## 4. Preprocess + extract features
```
python -c "from pathlib import Path; from src.preprocessing import build_feature_set; build_feature_set(Path('data/raw/confused/EEG_data.csv'), Path('data/processed'), Path('data/features'))"
```

## 5. Train model
```
python -c "from pathlib import Path; from src.train import train_pipeline; train_pipeline(Path('data/features/feature_set.csv'), Path('models'))"
```

## 6. Run app
```
python backend/app.py
```

Open in browser:
```
http://127.0.0.1:5000/
```
