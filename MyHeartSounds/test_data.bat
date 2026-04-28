@echo off
python test_only.py --model_path artifacts/model.pkl --scaler_path artifacts/scaler.pkl --test_data_dir "F:/Project/TestHeartSounds" --out_dir test_results
pause