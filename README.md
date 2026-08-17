# Kaggle Cheat Sheet

## Workflow

### Download once
kaggle competitions download -c titanic -p data
unzip data/titanic.zip -d data

### Train + generate submission
python main.py

### Submit
kaggle competitions submit \
  -c titanic \
  -f submission.csv \
  -m "RF v3 - new age features"

### Check score
kaggle competitions submissions -c titanic

## Download competition

```sh
kaggle competitions download titanic -p data
````

## Push to Hendrix

```sh
rsync -avP --exclude='results/' competitions/titanic/ hendrix:~/kaggle-runs/titanic/
```

## Train on GPU

```sh
ssh hendrix 'cd ~/kaggle-runs/titanic && srun -p gpu --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=02:00:00 python main.py'
```

## Interactive GPU shell

```sh
ssh hendrix
cd ~/kaggle-runs/titanic

srun -p gpu --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=02:00:00 --pty bash
```

Then:

```sh
python main.py
nvidia-smi
```

## Pull results

```sh
rsync -avP hendrix:~/kaggle-runs/titanic/results/ competitions/titanic/results/
```

## Workflow

```text
edit locally
→ push with rsync
→ train with srun
→ pull results with rsync
```

Local PC = source of truth.
Hendrix = temporary compute only.

# How to use more workers/cpus
```
srun -p cpu \
  --ntasks=1 \
  --cpus-per-task=16 \
  --mem=8G \
  --time=02:00:00 \
  python main.py

# 16 cpu's
--cpus-per-task=16

# 16 workers
RandomForestClassifier(
    n_jobs=16,
)
```

