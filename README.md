# DyBAN: Dynamic Behavior-Aware Network

## Environment

```bash
conda env create -f environment.yml
conda activate dyban
```

## Usage

### OTC

```bash
python main.py --dataset otc --num_neighbors 15 10 --num_timeslots 10 --hidden_channels 128 --heads 8 --dropout 0.7 --lr 5e-4 --epochs 10 --gpu 0 --num_workers 0  --model dyban --history_retrieve mean --recurrent gru --tau 0.02 --batch_size 256 --use_tempo --score_mode raw --behavior_memory_gate --behavior_memory_mode retrieve_only
```

### Alpha

```bash
python main.py --dataset alpha --num_neighbors 15 10 --hidden_channels 128 --num_timeslots 20 --heads 4 --dropout 0.5 --lr 5e-4 --epochs 20 --gpu 0 --num_workers 0 --model dyban --history_retrieve mean --recurrent gru --tau 0.02 --batch_size 256 --use_tempo --score_mode raw --behavior_memory_gate --behavior_memory_mode retrieve_only
```

### Reddit

```bash
python main.py --dataset reddit --num_neighbors 30 15 --hidden_channels 128 --num_timeslots 5 --heads 8 --dropout 0.7 --lr 1e-4 --epochs 10 --gpu 0 --num_workers 0 --model dyban --history_retrieve mean --recurrent gru --tau 0.02 --batch_size 256 --use_tempo --score_mode raw --behavior_memory_gate --behavior_memory_mode retrieve_only --zero_edge
```

### Wikipedia

```bash
python main.py --dataset wikipedia --num_neighbors 15 10 --hidden_channels 64 --num_timeslots 14 --heads 8 --dropout 0.3 --lr 1e-4 --epochs 10 --gpu 0 --num_workers 0 --model dyban --history_retrieve mean --recurrent gru --tau 0.02 --batch_size 256 --use_tempo --score_mode raw --gamma 0.1 --behavior_memory_gate --behavior_memory_mode retrieve_only
```

## Datasets

Wikipedia and Reddit datasets are from [JODIE](http://snap.stanford.edu/jodie/). Download the CSV files and place them under `data/`.
