"""Vanilla-specific inputs and metadata; fitting remains in main.ipynb."""
import numpy as np
from benchmark.preparation import PreparedBaseline
from .model import UnrestrictedModel


def prepare_baseline(*, args, seed, data_module, fit_seq, fit_temperature,
                     test_seq, test_temperature, out_subdir):
    return PreparedBaseline(
        model=UnrestrictedModel.from_seq(fit_seq, use_his_temp=False),
        fit_seq=fit_seq,
        fit_temperature=fit_temperature,
        model_test_seq={"forecast_time": np.asarray(test_seq["forecast_time"]).reshape(-1, 1)},
        model_test_temperature=np.asarray(test_temperature).reshape(-1, 1),
        test_seq=test_seq,
        test_temperature=test_temperature,
        protocol="vanilla_trainval_all_hours_v2",
        extra_info={
            "feature_scaling": "StandardScaler_fit_on_trainval",
            "temperature_scaling": "DataModule_train_only_temp_scaler",
            "target_scaling": "DataModule_train_only_load_scaler",
        },
    )


def finalize_baseline(prepared, prediction):
    """Return model-specific export metadata after fitting."""
    return prepared.extra_info
