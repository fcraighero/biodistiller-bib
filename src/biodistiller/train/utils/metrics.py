def get_metric_mode(task_name):
    if task_name == "regression":
        return "val_R2", "max"
    elif task_name == "multiclass":
        return "val_MCC", "max"
    elif task_name == "multilabel":
        return "val_MCC", "max"
    else:
        raise ValueError(f"{task_name} not supported")