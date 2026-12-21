"""
Train and test a desired model given the model and number of traits.
Make sure to only run this file while in the current `mds_models_and_retraining/` directory.

Usage:
python3 main.py --model bilinear_gd --traits 2 --dataset all --loss mape --top-genes 50 --inputs '{"epochs":10000}'

OR shorthand:
python3 main.py -m bilinear_gd -t=2 -d=all -l=mape -g=50 -i '{"epochs":10000}'

==================
    Arguments
==================
required:
--model (-m): the model name, e.g. bilinear_gd. To see possible options, run `python3 main.py -h`
--traits (-t): the number of hidden traits the model should learn, e.g. 3
--dataset (-d): which dataset to train/test on. To see possible options, run `python3 main.py -h`

optional:
--loss (-l): which loss metric to use (mse or mape)
--top-genes (-g): how many genes to use during training (uses the top N genes best for prediction)
--inputs (-i): model hyperparameters or other model inputs (use JSON format)
--verbose-folders: whether to name the final folder by hyperparameter values or a run number
--no-plots: don't create any plots if --no-plots is specified
--plot-traits: whether to make the trait-vs-gr plots. These are only plotted if --traits=2.
--show-plots: display plots if --show-plots is specified (will not show anything if --no-plots)
"""
from __future__ import annotations
import os
import json
import inspect
import argparse
from pathlib import Path
from typing import get_args
import numpy as np
import pandas as pd

from plot import plots_for_2_traits, plot_scatter
from preprocess import Subset, load_data, split_and_preprocess
from models.model_list import ModelName, model_class_from_name
from models.literals import LossMetric
from preprocess import Data, SplitScheme


def main():
    model_names = get_args(ModelName)
    subsets = get_args(Subset)
    split_schemes = get_args(SplitScheme)
    loss_metrics = get_args(LossMetric)
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model", type=str, required=True, choices=model_names,
                    help="Name of the model to use.")
    ap.add_argument("-t", "--traits", type=int, required=True,
                    help="How many hidden traits the model should learn, e.g. 3")
    ap.add_argument("-d", "--dataset", type=str, required=True, choices=subsets,
                    help="Which dataset (subset) to use.")
    ap.add_argument("--split-scheme", type=str, default=None, choices=split_schemes,
                    help="Train/test splitting scheme")
    ap.add_argument("-l", "--loss", type=str, default="mse", choices=loss_metrics,
                    help="Type of loss the model should use during training.")
    ap.add_argument("-g", "--top-genes", type=int,
                    help="Only use the top N most predictive genes during training/evaluation")
    ap.add_argument("-i", "--inputs", type=json.loads, default={},
                    help="Additional model hyperparameters or other inputs (use JSON format)")
    ap.add_argument("--no-plots", action="store_true",
                    help="If specified, will not create any plots")
    ap.add_argument("--plot-traits", action="store_true",
                    help="If specified (and --traits=2), creates plots of traits vs growth rate")
    ap.add_argument("--show-plots", action="store_true",
                    help="whether to display plots. If specified, will show several plots")
    ap.add_argument("--verbose-folders", action="store_true",
                    help="whether to name the final folder by hyperparameter values or a run number")
    args = ap.parse_args()

    validate_inputs(
        model_name=args.model,
        num_traits=args.traits,
        subset=args.dataset,
        loss_metric=args.loss,
        split_scheme=args.split_scheme,
        model_inputs=args.inputs,
    )

    train_and_test(
        model_name=args.model,
        subset=args.dataset,
        num_traits=args.traits,
        loss_metric=args.loss,
        top_genes=args.top_genes,
        model_inputs=args.inputs,
        split_scheme=args.split_scheme,
        make_plots=not args.no_plots,
        plot_traits=args.plot_traits,
        show_plots=args.show_plots,
        verbose_folders=args.verbose_folders,
    )


def validate_inputs(
        model_name:ModelName,
        num_traits:int,
        subset:Subset,
        loss_metric:LossMetric,
        split_scheme:SplitScheme,
        model_inputs:dict,
):
    models = get_args(ModelName)
    subsets = get_args(Subset)
    loss_metrics = get_args(LossMetric)
    split_schemes = get_args(SplitScheme)
    model_msg = f"model ({model_name}) must be one of the following: {models}"
    dataset_msg = f"dataset ({subset}) must be one of the following: {subsets}"
    loss_msg = f"loss_metric ({loss_metric}) must be one of the following: {loss_metrics}"
    traits_msg = f"traits must be > 0 but was {num_traits}"
    split_scheme_msg = f"split_scheme ({split_scheme}) must be None or one of the following: {split_schemes}"
    model_inputs_msg = f"model_inputs must be of type 'dict' but was type {type(model_inputs)}"
    assert model_name in models, model_msg
    assert subset in subsets, dataset_msg
    assert loss_metric in loss_metrics, loss_msg
    assert (split_scheme is None) or (split_scheme in split_schemes), split_scheme_msg
    assert num_traits > 0, traits_msg
    assert isinstance(model_inputs, dict), model_inputs_msg

    # Check that any parameters aren't overwritten by model inputs
    duplicated_metrics = {  # parameters that can also be specified by model inputs
        "loss_metric":loss_metric,
        "num_traits":num_traits,
    }
    for param, val in duplicated_metrics.items():
        if param in model_inputs and val != model_inputs[param]:
            raise ValueError(
                f"{param} ({val}) does not match model_inputs['{param}'] ({model_inputs['param']})"
            )


def train_and_test(
        model_name:ModelName,
        subset:Subset,
        num_traits:int,
        loss_metric:LossMetric,
        top_genes:int|None=None,
        model_inputs:dict|None=None,
        split_scheme:SplitScheme | None = None,
        make_plots:bool=True,
        plot_traits:bool=False,
        show_plots:bool=False,
        verbose_folders:bool=False,
        print_msgs:bool=True,
        specification_path:str|None=None,
        loaded_data:Data|None=None,
) -> tuple[dict, dict]:
    """Train and test a model. 
    Output predictions are saved to ./outputs/.../predictions.csv in the relevant directory (...)
    hyperparameters and training settings are saved to ./outputs/.../settings.json

    specification_path and loaded_data are only used by run_many.py
    """
    if split_scheme is None:
        split_scheme = "group10" if subset=="baumstark" else "split80"
    if model_inputs is None:
        model_inputs = {}
    if "seed" not in model_inputs:
        model_inputs["seed"] = 0
    validate_inputs(
        model_name=model_name,
        num_traits=num_traits,
        subset=subset,
        loss_metric=loss_metric,
        split_scheme=split_scheme,
        model_inputs=model_inputs,
    )
    # handle if num_traits, seed, loss_metric were also passed in as model_inputs
    model_inputs = model_inputs.copy()
    for param in ("num_traits","loss_metric"):
        if param in model_inputs:
            del model_inputs[param]
    # Validate data-loading requirements
    if split_scheme == "group10" and loaded_data is not None:
        raise ValueError(
            "loaded_data must be None when using group10. "
            "The data must be loaded internally."
        )
    if split_scheme != "group10" and subset == "baumstark":
        print(f"WARNING: baumstark subset should be run with split_scheme='group10', not '{split_scheme}'.")
        answer = input("Would you like to change it to group10? (y/n)")
        if answer.lower() not in ("n", "no"):
            split_scheme = "group10"

    # get hyperparameters and training settings to save for reproducibility
    settings = _get_settings_dict(
        model_name=model_name,
        num_traits=num_traits,
        subset=subset,
        loss_metric=loss_metric,
        split_scheme=split_scheme,
        model_inputs=model_inputs,
    )
    output_dir, plot_dir = _get_run_folders(
        settings=settings,
        make_plot_folders=make_plots,
        verbose_folders=verbose_folders,
        specification_path=specification_path,
    )
    with open(f"{output_dir}/settings.json", "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=4)
    # Load data
    if loaded_data is None:
        data = load_data(subset, print_msgs=print_msgs)
    else:
        data = loaded_data

    # Choose folds
    folds = range(10) if split_scheme == "group10" else [0]
    model_class = model_class_from_name(model_name)

    all_train_results = []
    all_test_results = []
    all_train_metrics = []
    all_test_metrics = []
    all_results_w_meta = []

    for fold in folds:
        # Create train/test split
        split = split_and_preprocess(
            data=data,
            split_scheme=split_scheme,
            fold=fold,
            top_genes=top_genes,
        )
        # Create a new model for every fold
        model = model_class(
            num_traits=num_traits,
            loss_metric=loss_metric,
            **model_inputs
        )
        # Train
        model, train_results = _train(
            model=model,
            X_gene_tr=split.X_gene_tr,
            X_env_tr=split.X_env_tr,
            y_tr=split.y_tr,
        )
        # Test
        test_results = _test(
            model=model,
            X_gene_te=split.X_gene_te,
            X_env_te=split.X_env_te,
            y_te=split.y_te,
        )
        # Attach sample data
        train_df = data.info.iloc[split.train]
        test_df = data.info.iloc[split.test]
        train_results.insert(0, "row", split.train)
        train_results["fold"] = fold
        test_results.insert(0, "row", split.test)
        test_results["fold"] = fold
        # keep only crucial data for plain train and test results 
        train_results_w_meta = train_results.copy()
        test_results_w_meta = test_results.copy()
        crucial_cols = ["row", "set", "actual", "predicted", "fold"]
        train_results = train_results[crucial_cols]
        test_results = test_results[crucial_cols]
        # Attach sample metadata
        train_results_w_meta["experiment"] = train_df["experiment"]
        train_results_w_meta["lab"] = train_df["lab"]
        test_results_w_meta["experiment"] = test_df["experiment"]
        test_results_w_meta["lab"] = test_df["lab"]
        results_w_meta = pd.concat([train_results_w_meta, test_results_w_meta])
        all_results_w_meta.append(results_w_meta)
        # Calculate metrics for this fold
        fold_train_metrics = metrics(
            train_results["actual"],
            train_results["predicted"]
        )
        fold_test_metrics = metrics(
            test_results["actual"],
            test_results["predicted"]
        )
        all_train_metrics.append(fold_train_metrics)
        all_test_metrics.append(fold_test_metrics)
        all_train_results.append(train_results)
        all_test_results.append(test_results)
        if print_msgs:
            if len(folds) > 1:
                print(f"\nFold {fold}")
                print("Training Metrics:", fold_train_metrics)
                print("Testing Metrics:", fold_test_metrics)
            else:
                print("Training metrics:")
                for label, metric in fold_train_metrics.items():
                    print(f"\t{label}: {metric}")
                print("Testing metrics")
                for label, metric in fold_test_metrics.items():
                    print(f"\t{label}: {metric}")

    # Combine training and test predictions from all folds
    combined_predictions = pd.concat(all_train_results + all_test_results, ignore_index=True)
    predictions_path = f"{output_dir}/predictions.csv"
    combined_predictions.to_csv(predictions_path, index=False)
    combined_metadata_predictions = pd.concat(all_results_w_meta, ignore_index=True)
    combined_metadata_predictions.to_csv(f"{output_dir}/metadata_w_predictions.csv", index=False)

    # Aggregate metrics across folds
    mean_train_metrics = {
        key: round(float(np.mean([m[key] for m in all_train_metrics])),3)
        for key in all_train_metrics[0]
    }
    mean_test_metrics = {
        key: round(float(np.mean([m[key] for m in all_test_metrics])),3)
        for key in all_test_metrics[0]
    }
    if len(folds) > 1 and print_msgs:
        std_train_metrics = {
            key: round(float(np.std([m[key] for m in all_train_metrics])),3)
            for key in all_train_metrics[0]
        }
        std_test_metrics = {
            key: round(float(np.std([m[key] for m in all_test_metrics])),3)
            for key in all_test_metrics[0]
        }
        print("\nFinal results (mean ± std dev.)")
        print("Training Metrics:")
        for key in mean_train_metrics:
            print(f"\t{key}:", mean_train_metrics[key], "±", std_train_metrics[key])
        print("Testing Metrics:", mean_test_metrics, "±", std_test_metrics)
        for key in mean_test_metrics:
            print(f"\t{key}:", mean_test_metrics[key], "±", std_test_metrics[key])
    if make_plots:
        model_title = get_model_title(model_name)
        plot_scatter(
            combined_predictions=combined_predictions,
            show=show_plots, plot_dir=plot_dir,
            title=f"{model_title} Predictions")
        if num_traits == 2 and hasattr(model, "trait_values") and plot_traits:
            plots_for_2_traits(
                predictions_df=combined_metadata_predictions,
                show=show_plots,
                plot_dir=plot_dir,
                fold=0,
            )
    print("Output predictions saved to", predictions_path)
    return mean_train_metrics, mean_test_metrics


def metrics(y_true, y_pred, slow_grower_limit=0.25, round_digits=3):
    y_true = np.asarray(y_true, dtype=float).flatten()
    y_pred = np.asarray(y_pred, dtype=float).flatten()
    r = np.corrcoef(y_true, y_pred)[0, 1]
    r_squared = 1 - (
        np.sum((y_true - y_pred) ** 2) /
        np.sum((y_true - y_true.mean()) ** 2)
    )
    positive_preds = np.clip(y_pred, 1e-3, None)
    positive_truths = np.clip(y_true, 1e-3, None)
    ratio = (
        np.maximum(positive_preds, y_true) /
        np.minimum(positive_preds, y_true)
    )
    slow_growers = y_true < slow_grower_limit
    mae_slow_growers = (
        np.mean(np.abs(y_true[slow_growers] - y_pred[slow_growers]))
        if np.any(slow_growers) else np.nan
    )
    return {
        "R2": round(float(r_squared), round_digits),
        "r": round(float(r), round_digits),
        "geo_ratio_err": round(float(np.exp(np.mean(np.log(ratio)))), round_digits),
        "within_1_5x": round(float(np.mean(ratio <= 1.5)), round_digits),
        "mse": round(float(np.mean((y_true-y_pred)**2)), round_digits),
        "mape": round(float(np.mean(np.abs(y_pred-y_true)/positive_truths)), round_digits),
        "mae": round(float(np.mean(np.abs(y_true - y_pred))),round_digits),
        "mae_slow_growers":mae_slow_growers
    }

def get_model_title(model_name:str):
    model_titles = {
        # Nonlinear Models
        "bi_encoder":"Bi-Encoder",
        "bi_piecewise":"Bi-Piecewise",
        "bilinear_piecewise":"Bilinear Piecewise",
        # Bilinear Models
        "bilinear_gd":"Bilinear GD",
        "bilinear_als": "Bilinear ALS",
        # Baseline Models
        "predict_mean": "Mean Baseline",
    }
    if model_name in model_titles:
        return model_titles[model_name]
    # If model name is unknown, create its title manually
    model_words = [word.title() for word in model_name.split("_")]
    title = ""
    if model_words[0] == "Bi" and len(model_words) > 1:
        title = f"{model_words[0]}-{model_words[1]}"
        if len(model_words) > 2:
            title += " " + " ".join(model_words[2:])
    else:
        title = " ".join(model_words)
    return title

# =======================================
#           HELPER FUNCTIONS
# =======================================

def _train(
        model,
        X_gene_tr: np.ndarray,
        X_env_tr: np.ndarray,
        y_tr: np.ndarray,
):
    fitted_model = model.fit(
        X_gene_tr,
        X_env_tr,
        y_tr
    )
    # Training predictions
    y_pred = fitted_model.predict(X_gene_tr, X_env_tr)
    results = pd.DataFrame({
        "actual": np.asarray(y_tr).flatten(),
        "predicted": np.asarray(y_pred).flatten()
    })
    results["set"] = "train"
    _add_traits_to_results(fitted_model, results)
    return fitted_model, results


def _test(model,
        X_gene_te: np.ndarray,
        X_env_te: np.ndarray,
        y_te: np.ndarray,
):
    # Generate predictions using the already-trained model
    y_pred = model.predict(X_gene_te, X_env_te)
    # Create results DataFrame
    results = pd.DataFrame({
        "actual": np.asarray(y_te).flatten(),
        "predicted": np.asarray(y_pred).flatten()
    })
    results["set"] = "test"
    results = _add_traits_to_results(model, results)
    return results

def _add_traits_to_results(model, results:pd.DataFrame):
    """Extract calculated trait values for each row in results"""
    if hasattr(model, "trait_values"):
        traits = model.trait_values.copy().reset_index(drop=True)
        results = pd.concat([results, traits], axis=1)
        # Calculate mixed traits
        i = 1
        while True:
            gene_col = f"gene_trait_{i}"
            env_col = f"env_trait_{i}"
            if gene_col in traits.columns and env_col in traits.columns:
                results[gene_col] = traits[gene_col]
                results[env_col] = traits[env_col]
                results[f"mixed_trait_{i}"] = (
                    results[gene_col] * results[env_col]
                )
            else:
                break
            i += 1
    return results

def _get_settings_dict(
        model_name:ModelName,
        num_traits:int,
        subset:Subset,
        loss_metric:LossMetric,
        split_scheme:SplitScheme,
        model_inputs:dict,
):
    """Get a dictionary of all settings that determine a train/test run, including model defaults"""
    given_settings = {
        "model_name":model_name,
        "num_traits":num_traits,
        "subset":subset,
        "loss_metric":loss_metric,
        "split_scheme":split_scheme,
    }
    model_cls = model_class_from_name(model_name)
    model_defaults = _get_init_defaults(model_cls)
    hyperparams = {k:v for k,v in model_defaults.items() if "print" not in k}
    hyperparams.update(model_inputs)
    inputs = {k:v for k,v in hyperparams.items() if k not in given_settings}
    settings_dict = given_settings
    settings_dict["model_inputs"] = inputs
    return settings_dict

def _get_init_defaults(cls):
    sig = inspect.signature(cls.__init__)
    return {
        name: param.default
        for name, param in sig.parameters.items()
        if param.default is not inspect.Parameter.empty
        and name != "self"
    }

def _get_run_folders(
        settings:dict,
        make_plot_folders:bool,
        verbose_folders:bool = False,
        specification_path:str|None = None,
) -> tuple[str, str]:
    """Make (or find) output folder and optionally make the plot folder for train_and_test().
    Save the settings in output_dir/settings.json for reproducibility
    `settings` is the dict returned by _get_settings_dict()
    Returns (output_dir, plot_dir) as strings.
    """
    if specification_path is not None:
        output_dir = f"./outputs/{specification_path}"
        os.makedirs(output_dir, exist_ok=True)
        plot_dir = f"./plots/{specification_path}"
        if make_plot_folders:
            os.makedirs(plot_dir, exist_ok=True)
        return (output_dir, plot_dir)

    model_name = settings["model_name"]
    num_traits = settings["num_traits"]
    subset = settings["subset"]
    loss_metric = settings["loss_metric"]
    split_scheme = settings["split_scheme"]
    specification = f"{model_name}/{num_traits}_traits/{subset}/{loss_metric}"
    smart_split = "group10" if subset=="baumstark" else "split80"
    if split_scheme != smart_split:
        # encode split_scheme into the folder path if it's an unexpected value
        specification += f"/{split_scheme}"

    # Final folder: don't overwrite runs with different settings
    output_base = f"./outputs/{specification}"
    run_folder = _get_matching_run_dir_name(
        output_base=output_base,
        settings=settings,
        verbose_folders=verbose_folders,
    )
    specification += f"/{run_folder}"

    output_dir = f"./outputs/{specification}"
    os.makedirs(output_dir, exist_ok=True)
    plot_dir = f"./plots/{specification}"
    if make_plot_folders:
        os.makedirs(plot_dir, exist_ok=True)
    return output_dir, plot_dir

def _get_matching_run_dir_name(output_base:str, settings:dict, verbose_folders:bool) -> str:
    """Find the directory that has the same run settings as the given `settings` param.
    The directory name does not contain any parent folders; just the final folder name
    
    If `verbose_folders` is True, find the folder by name.
    Otherwise, look through all numbered folders (e.g. "3") and find it by its settings.json file
    """
    def verbose_folder_name(settings:dict):
        train_settings = ("model_name", "num_traits", "split_scheme", "subset", "loss_metric")
        hyperparams = {k:v for k,v in settings.items() if k not in train_settings}
        sorted_hyperparams = dict(sorted(hyperparams.items()))
        return "__".join([f"{key}_{value}" for key, value in sorted_hyperparams.items()])
    if verbose_folders:
        return verbose_folder_name(settings)
    # Find existing numbered run directories.
    output_base_path = Path(output_base)
    output_base_path.mkdir(parents=True, exist_ok=True)
    run_numbers = {
        int(path.name)
        for path in output_base_path.iterdir()
        if path.is_dir() and path.name.isdigit()
    }
    max_run = max(run_numbers, default=-1)
    # Search existing runs from highest to lowest (highest is more recent), ignoring gaps.
    for n in sorted(run_numbers, reverse=True):
        settings_path = output_base_path / str(n) / "settings.json"
        if not settings_path.is_file():
            continue
        try:
            existing_settings = json.loads(settings_path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if existing_settings == settings:
            return str(n)
    # Create a new run if no matching settings were found.
    return str(max_run + 1)


if __name__ == "__main__":
    main()
