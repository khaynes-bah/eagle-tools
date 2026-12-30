from types import SimpleNamespace
from unittest import mock

import pytest

from eagle.tools import amlsync


def test_get_aml_tracking_uri_uses_environment_credentials(monkeypatch):
    values = {
        "AZURE_SUBSCRIPTION_ID": "subscription",
        "AZUREML_ARM_RESOURCEGROUP": "resource-group",
        "AZUREML_ARM_WORKSPACE_NAME": "workspace",
    }
    for key, value in values.items():
        monkeypatch.setenv(key, value)

    credential = mock.sentinel.credential
    credential_factory = mock.Mock(return_value=credential)
    workspace = mock.Mock(mlflow_tracking_uri="https://tracking.example")
    ml_client = mock.Mock(workspace_name="workspace")
    ml_client.workspaces.get.return_value = workspace
    ml_client_factory = mock.Mock(return_value=ml_client)
    monkeypatch.setattr(amlsync, "DefaultAzureCredential", credential_factory)
    monkeypatch.setattr(amlsync, "MLClient", ml_client_factory)

    result = amlsync.get_aml_tracking_uri()

    assert result == "https://tracking.example"
    credential_factory.assert_called_once_with()
    ml_client_factory.assert_called_once_with(
        credential,
        "subscription",
        "resource-group",
        "workspace",
    )
    ml_client.workspaces.get.assert_called_once_with("workspace")


def test_log_params_by_category_as_artifacts_groups_parameters(monkeypatch):
    log_dict = mock.Mock()
    monkeypatch.setattr(amlsync.mlflow, "log_dict", log_dict)
    params = {
        "config.learning_rate": 0.1,
        "metadata.commit": "abc123",
        "batch_size": 32,
        "config.optimizer": "adam",
        "metadata.owner": "team",
    }

    amlsync.log_params_by_category_as_artifacts(params)

    assert log_dict.call_args_list == [
        mock.call(
            {"config.learning_rate": 0.1, "config.optimizer": "adam"},
            "parameters/config_parameters.json",
        ),
        mock.call(
            {"metadata.commit": "abc123", "metadata.owner": "team"},
            "parameters/metadata_parameters.json",
        ),
        mock.call({"batch_size": 32}, "parameters/other_parameters.json"),
    ]


def test_log_params_by_category_as_artifacts_ignores_empty_input(monkeypatch):
    log_dict = mock.Mock()
    monkeypatch.setattr(amlsync.mlflow, "log_dict", log_dict)

    amlsync.log_params_by_category_as_artifacts({})

    log_dict.assert_not_called()


def test_log_metrics_in_batches_gathers_and_submits_100_item_batches(monkeypatch):
    histories = {
        "rmse": [
            SimpleNamespace(key="rmse", value=float(index), timestamp=index, step=index)
            for index in range(60)
        ],
        "mae": [
            SimpleNamespace(key="mae", value=float(index), timestamp=index, step=index)
            for index in range(41)
        ],
    }
    local_client = mock.Mock()
    local_client.get_metric_history.side_effect = lambda _run_id, key: histories[key]
    remote_client = mock.Mock()
    converted_metrics = [mock.Mock(name=f"metric_{index}") for index in range(101)]
    metric_constructor = mock.Mock(side_effect=converted_metrics)
    sleep = mock.Mock()
    monkeypatch.setattr(amlsync, "Metric", metric_constructor)
    monkeypatch.setattr(amlsync.time, "sleep", sleep)

    amlsync.log_metrics_in_batches(
        local_client,
        remote_client,
        "local-run",
        "remote-run",
        {"rmse": {}, "mae": {}},
    )

    assert local_client.get_metric_history.call_args_list == [
        mock.call("local-run", "rmse"),
        mock.call("local-run", "mae"),
    ]
    assert metric_constructor.call_count == 101
    assert metric_constructor.call_args_list[0] == mock.call(
        key="rmse", value=0.0, timestamp=0, step=0
    )
    assert metric_constructor.call_args_list[-1] == mock.call(
        key="mae", value=40.0, timestamp=40, step=40
    )
    batches = [call.kwargs["metrics"] for call in remote_client.log_batch.call_args_list]
    assert [len(batch) for batch in batches] == [100, 1]
    assert batches[0] == converted_metrics[:100]
    assert batches[1] == converted_metrics[100:]
    assert remote_client.log_batch.call_args_list == [
        mock.call(run_id="remote-run", metrics=converted_metrics[:100]),
        mock.call(run_id="remote-run", metrics=converted_metrics[100:]),
    ]
    assert sleep.call_args_list == [mock.call(0.5), mock.call(0.5)]


def test_log_metrics_in_batches_ignores_empty_history(monkeypatch):
    local_client = mock.Mock()
    local_client.get_metric_history.return_value = []
    remote_client = mock.Mock()
    sleep = mock.Mock()
    monkeypatch.setattr(amlsync.time, "sleep", sleep)

    amlsync.log_metrics_in_batches(
        local_client,
        remote_client,
        "local-run",
        "remote-run",
        {"rmse": {}},
    )

    local_client.get_metric_history.assert_called_once_with("local-run", "rmse")
    remote_client.log_batch.assert_not_called()
    sleep.assert_not_called()


def test_main_returns_without_remote_initialization_when_no_runs(tmp_path, monkeypatch):
    setup_log = mock.Mock()
    local_client = mock.Mock()
    local_client.search_runs.return_value = []
    client_factory = mock.Mock(return_value=local_client)
    get_tracking_uri = mock.Mock()
    set_tracking_uri = mock.Mock()
    monkeypatch.setattr(amlsync, "setup_simple_log", setup_log)
    monkeypatch.setattr(amlsync, "MlflowClient", client_factory)
    monkeypatch.setattr(amlsync, "get_aml_tracking_uri", get_tracking_uri)
    monkeypatch.setattr(amlsync.mlflow, "set_tracking_uri", set_tracking_uri)

    amlsync.main(str(tmp_path), "local-experiment", "remote-experiment")

    setup_log.assert_called_once_with()
    client_factory.assert_called_once_with(tracking_uri=f"file://{tmp_path}")
    local_client.search_runs.assert_called_once_with(experiment_ids=["local-experiment"])
    get_tracking_uri.assert_not_called()
    set_tracking_uri.assert_not_called()


@pytest.mark.parametrize(
    ("existing_experiment_id", "artifact_name"),
    [(None, None), ("existing-remote-id", "result.txt")],
)
def test_main_orchestrates_remote_sync_and_optional_artifacts(
    tmp_path, monkeypatch, existing_experiment_id, artifact_name
):
    offline_path = tmp_path / "offline"
    local_id = "local-experiment"
    local_run_id = "local-run-id"
    artifact_dir = offline_path / local_id / local_run_id / "artifacts"
    if artifact_name is not None:
        artifact_dir.mkdir(parents=True)
        (artifact_dir / artifact_name).write_text("artifact")

    local_run = SimpleNamespace(
        info=SimpleNamespace(run_id=local_run_id),
        data=SimpleNamespace(
            params={"config.learning_rate": 0.1},
            metrics={"rmse": 1.0},
        ),
    )
    local_client = mock.Mock()
    local_client.search_runs.return_value = [local_run]
    local_client.get_run.return_value = local_run
    remote_client = mock.Mock()
    client_factory = mock.Mock(side_effect=[local_client, remote_client])
    remote_experiment = (
        None
        if existing_experiment_id is None
        else SimpleNamespace(experiment_id=existing_experiment_id)
    )
    created_experiment_id = "created-remote-id"
    remote_run = SimpleNamespace(info=SimpleNamespace(run_id="remote-run-id"))
    run_context = mock.MagicMock()
    run_context.__enter__.return_value = remote_run
    setup_log = mock.Mock()
    get_tracking_uri = mock.Mock(return_value="https://tracking.example")
    set_tracking_uri = mock.Mock()
    get_experiment = mock.Mock(return_value=remote_experiment)
    create_experiment = mock.Mock(return_value=created_experiment_id)
    start_run = mock.Mock(return_value=run_context)
    log_params = mock.Mock()
    log_metrics = mock.Mock()
    log_artifacts = mock.Mock()

    monkeypatch.setattr(amlsync, "setup_simple_log", setup_log)
    monkeypatch.setattr(amlsync, "MlflowClient", client_factory)
    monkeypatch.setattr(amlsync, "get_aml_tracking_uri", get_tracking_uri)
    monkeypatch.setattr(amlsync, "log_params_by_category_as_artifacts", log_params)
    monkeypatch.setattr(amlsync, "log_metrics_in_batches", log_metrics)
    monkeypatch.setattr(amlsync.mlflow, "set_tracking_uri", set_tracking_uri)
    monkeypatch.setattr(amlsync.mlflow, "get_experiment_by_name", get_experiment)
    monkeypatch.setattr(amlsync.mlflow, "create_experiment", create_experiment)
    monkeypatch.setattr(amlsync.mlflow, "start_run", start_run)
    monkeypatch.setattr(amlsync.mlflow, "log_artifacts", log_artifacts)

    amlsync.main(str(offline_path), local_id, "remote-experiment")

    setup_log.assert_called_once_with()
    assert client_factory.call_args_list == [
        mock.call(tracking_uri=f"file://{offline_path}"),
        mock.call(tracking_uri="https://tracking.example"),
    ]
    local_client.search_runs.assert_called_once_with(experiment_ids=[local_id])
    get_tracking_uri.assert_called_once_with()
    set_tracking_uri.assert_called_once_with("https://tracking.example")
    get_experiment.assert_called_once_with("remote-experiment")
    if existing_experiment_id is None:
        create_experiment.assert_called_once_with("remote-experiment")
        expected_experiment_id = created_experiment_id
    else:
        create_experiment.assert_not_called()
        expected_experiment_id = existing_experiment_id
    start_run.assert_called_once_with(experiment_id=expected_experiment_id)
    local_client.get_run.assert_called_once_with(local_run_id)
    log_params.assert_called_once_with(local_run.data.params)
    log_metrics.assert_called_once_with(
        local_client,
        remote_client,
        local_run_id,
        "remote-run-id",
        local_run.data.metrics,
    )
    if artifact_name is None:
        log_artifacts.assert_not_called()
    else:
        log_artifacts.assert_called_once_with(str(artifact_dir))
