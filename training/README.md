# Training

Run these from inside this `training` folder:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python data_collection.py   # run once per mood: happy, sad, rock
python data_training.py     # trains model.h5 + labels.npy
python export_model.py      # copies the model into ../model for the website
```
