"""
Run an experiment of all permutations of the specified training and model settings.
Edit the following variables to suit your run:
    - subsets, models, traits, model_input_settings

Note: since it does all permutations, the number of experiments stack up very fast. 
Try starting with only 1-2 lists/parameters having more than one item/value.

Note: if `models` and the keys in `model_input_settings` don't match up, only the models
specified in `models` will be trained/tested.

Nomrmal run: 
python3 run_many.py

Run and delete all previous experiments:
python3 run_many.py --delete-previous
"""
from __future__ import annotations
import os
import json
import shutil
import argparse
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import torch
import pandas as pd
from preprocess import load_data
from main import train_and_test

using_gpu = torch.cuda.is_available()

# =====================================
#       Settings (edit manually)
# =====================================
MAKE_SCATTER_PLOTS:bool = True
MAKE_TRAIT_PLOTS:bool = False
SHOW_PLOTS:bool = False

subsets = [
    "all",
    # "baumstark",
    # "no_baumstark",
    # "mg1655",
    # "mg1655_no_baumstark",
]
models = [
    "bilinear_gd",
    "bilinear_als",
    "bi_encoder",
    "bilinear_piecewise",
    "bi_piecewise",
    "predict_mean",
]
traits = [
    # 1,
    2,
    # 3,
    # 4,
]
loss_metrics = [
    # "mse",
    "mape",
]

model_input_settings = {
    "bilinear_gd":{
        "epochs":[10_000],
        "gene_regularization":[0.001], 
        "env_regularization":[0.01],
        "connector":[
            "dot",
            # "one_minus_sin",
            # "cos_squared"
        ],
        "verbose":[False],
    },
    "bilinear_als":{
        "verbose":[False],
    },
    "bi_encoder":{
        "epochs": [
            # 100,
            # 500,
            # 1000,
            5000,
        ],
        "gene_hidden_layer_sizes": [
            # [0.5],
            # [0.3],
            # [0.1],
            # [0.5, 0.1],
            [0.5, 0.3],
            # [0.8, 0.5, 0.3],
            # [0.5, 0.3, 0.1],
        ],
        "env_hidden_layer_sizes": [
            # [0.5],
            # [0.3],
            # [0.1],
            [0.5, 0.3],
            # [0.3, 0.1],
        ],
        "gene_regularization": [
            # 0.001,
            0.0001,
            # 0.00001,
        ],
        "env_regularization": [
            # 0.1,
            # 0.01,
            0.001,
        ],
        "activation": [
            "relu",
            # "tanh",
            # "sigmoid",
        ],
        "verbose": [False],
    },
    "bilinear_piecewise":{
        "verbose":[False],
    },
    "bi_piecewise":{
        "verbose":[False],
    },
    "predict_mean":{
        "verbose":[False],
    },
}



# ============================
#    Running (do not edit)
# ============================
# global variables for building folders (initialized later)
EXPERIMENT_DIR = None       # e.g. outputs/experiments/3
VARIED_MODEL_INPUTS = None  # used to reduce verbosity of folder names

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delete-previous", action="store_true",
                    help="whether to delete all previous experiments")
    args = ap.parse_args()
    if args.delete_previous:
        print(
            "\nWARNING: --delete-previous was specified. This will delete all previous experiments."
            "\noutputs/experiments/ and plots/experiments/ folders will be deleted."
        )
        ans = input("Are you sure you want to continue? (y/n)\n")
        if ans in ("y", "yes"):
            print("Deleting previous experiments...\n")
            delete_previous_experiments()
        else:
            print("Keeping previous experiments\n")
    create_folders()
    find_varied_model_inputs()
    run_many()

def find_varied_model_inputs():
    varied_model_inputs = {model:[] for model in models}
    for model, input_settings in model_input_settings.items():
        for param, vals in input_settings.items():
            if len(vals) > 1:
                varied_model_inputs[model].append(param)
    global VARIED_MODEL_INPUTS
    VARIED_MODEL_INPUTS = varied_model_inputs

def create_folders():
    """Create experiment outputs and plots folders and write an experiment.json file outlining experiment parameters"""
    specifications = []
    for model in models:
        if isinstance(model, (tuple, list)):
            model = model[0]
        for num_traits in traits:
            for subset in subsets:
                spec = f"{model}/{num_traits}_traits/{subset}"
                specifications.append(spec)
    # create folders
    i = _next_experiment_i()
    output_base = f"./outputs/experiments/{i}"
    for specification in specifications:
        output_dir = f"{output_base}/{specification}"
        plot_dir = f"./plots/experiments/{i}/{specification}"
        os.makedirs(output_dir, exist_ok=False)
        if MAKE_SCATTER_PLOTS or MAKE_TRAIT_PLOTS:
            os.makedirs(plot_dir, exist_ok=False)
    # Create json file explaining experiment
    experiment = {
        "subsets": subsets,
        "models": models,
        "traits": traits,
        "model_input_settings": model_input_settings,
    }
    with open(f"{output_base}/experiment.json", "w", encoding="utf-8") as file:
        json.dump(experiment, file)

def _next_experiment_i():
    """Find the first unused experiment number (by directory)"""
    i = 0
    while True:
        output_base = f"./outputs/experiments/{i}"
        plot_base = f"./plots/experiments/{i}"
        if not any (os.path.exists(path) for path in (output_base, plot_base)):
            break
        i += 1
    global EXPERIMENT_DIR
    EXPERIMENT_DIR = f"experiments/{i}"
    return i

def delete_previous_experiments():
    for base_dir in ("./outputs/experiments", "./plots/experiments"):
        if os.path.exists(base_dir):
            shutil.rmtree(base_dir)


def run_single(args):
    """run a single experiment"""
    model_name, num_traits, subset, loss_metric, model_inputs, varied_inputs, experiment_dir, loaded_data = args
    param_strings = [
        f"{key}_{value}" for key, value in model_inputs.items()
        if key in varied_inputs  # only mention the inputs that vary to reduce verbosity
    ]
    settings_str = "__".join(param_strings)
    base_specification = f"{model_name}/{num_traits}_traits/{subset}/{loss_metric}"
    specification = base_specification + (f"/{settings_str}" if settings_str else "")
    train_metrics, test_metrics = train_and_test(
        model_name=model_name,
        num_traits=num_traits,
        subset=subset,
        loss_metric=loss_metric,
        make_plots=MAKE_SCATTER_PLOTS or MAKE_TRAIT_PLOTS,
        plot_traits=MAKE_TRAIT_PLOTS,
        show_plots=SHOW_PLOTS,
        model_inputs=model_inputs,
        specification_path=f"{experiment_dir}/{specification}",
        loaded_data=loaded_data,
        print_msgs=False,
    )
    results = {
        "model": model_name,
        "num_traits": num_traits,
        "subset": subset,
    }
    results.update(
        {
            **model_inputs,
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"test_{k}": v for k, v in test_metrics.items()},
        }
    )

    return results


def run_many():
    """Run multiple experiments"""
    experiments = []

    for subset in subsets:
        loaded_data = load_data(subset, print_msgs=False)
        for model_name in models:
            settings = model_input_settings.get(model_name, {})
            model_input_permutations = permute(settings)
            for loss_metric in loss_metrics:
                for num_traits in traits:
                    for model_inputs in model_input_permutations:
                        experiments.append(
                            (
                                model_name,
                                num_traits,
                                subset,
                                loss_metric,
                                model_inputs,
                                VARIED_MODEL_INPUTS.get(model_name, []),
                                EXPERIMENT_DIR,
                                loaded_data
                            )
                        )
    print(f"Running {len(experiments)} experiments")
    if using_gpu:
        # Run experiments sequentially on a GPU
        results = [run_single(experiment) for experiment in experiments]
    else:
        # Run experiments in parallel across many CPUs
        max_workers = min(os.cpu_count(), 8)
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            results = list(executor.map(run_single, experiments))

    df = pd.DataFrame(results)
    results_path = f"./outputs/{EXPERIMENT_DIR}/results.csv"
    df.to_csv(results_path, index=False)
    print(f"Saved experiment results to {results_path}")
    print(df)


def permute(inputs:dict):
    """Given a dictionary of string:list, return a list of dictionary permutations"""
    if not inputs:
        return [{},]
    keys = inputs.keys()
    values = inputs.values()
    return [
        dict(zip(keys, combination)) for combination in product(*values)
    ]

if __name__ == "__main__":
    main()
