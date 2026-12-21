from typing import Literal, get_args
from .bilinear_als import BilinearALS
from .bilinear_gd import BilinearGD
from .bi_encoder import BiEncoder
from .bi_piecewise import BiPiecewise
from .bilinear_piecewise import BilinearPiecewise
from .predict_mean import MeanBaseline

# type definition
ModelName = Literal[
    # Bi-nonlinear models
    "bi_encoder",
    "bi_piecewise",
    "bilinear_piecewise",
    # Bilinear Models
    "bilinear_gd",
    "bilinear_als",
    # Baseline Models
    "predict_mean",
]

def model_class_from_name(model_name:ModelName):
    """Given a model name, return its corresponding class implementation"""
    model_class_dict = {
        # Bi-nonlinear models
        "bi_encoder":BiEncoder,
        "bi_piecewise":BiPiecewise, # piecewise traits, connected by dot product
        "bilinear_piecewise":BilinearPiecewise, # linear traits, connected by piecewise functions
        # Bilinear Models
        "bilinear_gd":BilinearGD,
        "bilinear_als":BilinearALS,
        # Baseline Models
        "predict_mean":MeanBaseline,
    }
    if not isinstance(model_name, str):
        raise TypeError(
            f"model_name argument must be a string, but was {type(model_name)}."
            f"\n\tmodel_name: {model_name}"
        )
    model_names = get_args(ModelName)
    if model_name not in model_names:
        raise ValueError(
            f"model_name must be one of the following but was '{model_name}'."
            f"\n\tAllowed models: {model_names}"
        )
    if model_class_dict[model_name] is None:
        raise NotImplementedError(f"model '{model_name}' is not yet implemented.")
    return model_class_dict[model_name]
