"""
Tests for evaluating spectrum-and-number band math in the GUI process, without
starting a subprocess, and for image expressions still running in one.

``ProcessManager`` is patched in every test, so none starts a process.
"""

import sys
from unittest import mock

import numpy as np
import pytest

import tests.context  # noqa: F401

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QDialog

from test_utils.test_model import WiserTestModel
from wiser.bandmath import BandMathFunction, VariableType
from wiser.bandmath import evaluator
from wiser.bandmath.analyzer import get_bandmath_expr_info
from wiser.gui.bandmath_dialog import BandMathDialog, BandmathBatchJob
from wiser.gui.parallel_task import ParallelTaskInProcess, ParallelTaskState
from wiser.gui.subprocessing_manager import InProcessManager, ProcessManager


class FakeSubprocessTask(QObject):
    """Stands in for the task of a patched ``ProcessManager``; the test emits its signals."""

    started = Signal(object)
    status = Signal(object)
    succeeded = Signal(object)
    cancelled = Signal(object)
    error = Signal(object)
    finished = Signal()

    def get_result(self):
        return []


def patch_process_manager():
    """Patch ``ProcessManager`` to return a manager whose task is a ``FakeSubprocessTask``."""
    manager = mock.MagicMock(spec=ProcessManager)
    manager.get_task.return_value = FakeSubprocessTask()
    return mock.patch.object(evaluator, "ProcessManager", return_value=manager)


def spectrum(values):
    return (VariableType.SPECTRUM, np.asarray(values, dtype=np.float64))


class FailingFunction(BandMathFunction):
    """Analyzes as its argument's type and raises when applied."""

    def analyze(self, args):
        return args[0]

    def apply(self, args):
        raise ValueError("failing function applied")


FUNCTIONS = {"fail": FailingFunction()}


def start(expr, variables, functions=None, **callbacks):
    functions = functions or {}
    return evaluator.start_bandmath_evaluation(
        bandmath_expr=expr,
        expr_info=get_bandmath_expr_info(expr, variables, functions),
        result_name="result",
        cache=None,
        variables=variables,
        functions=functions,
        **callbacks,
    )


def test_spectrum_ratio_evaluates_without_a_subprocess():
    variables = {"S1": spectrum([2.0, 6.0, 9.0]), "S2": spectrum([1.0, 3.0, 3.0])}
    succeeded = mock.Mock()
    status = mock.Mock()
    started = mock.Mock()
    error = mock.Mock()

    with mock.patch.object(evaluator, "ProcessManager") as process_manager:
        manager = start(
            "S1 / S2",
            variables,
            succeeded_callback=succeeded,
            status_callback=status,
            started_callback=started,
            error_callback=error,
        )

    process_manager.assert_not_called()
    assert isinstance(manager, InProcessManager)
    started.assert_called_once_with(manager.get_task())
    error.assert_not_called()
    assert status.call_args_list[-1].args[0] == [
        "progress",
        {"Numerator": 1, "Denominator": 1, "Status": "Finished"},
    ]
    succeeded.assert_called_once()
    [(result_type, result, _, _)] = succeeded.call_args.args[0]
    assert result_type == VariableType.SPECTRUM
    np.testing.assert_array_equal(result, [2.0, 2.0, 3.0])
    assert succeeded.call_args.args[0] is manager.get_task().get_result()


def test_numbers_only_expression_evaluates_without_a_subprocess():
    succeeded = mock.Mock()
    with mock.patch.object(evaluator, "ProcessManager") as process_manager:
        start("(2 * 3 + 4) / 2", {}, succeeded_callback=succeeded)

    process_manager.assert_not_called()
    [(result_type, result, _, _)] = succeeded.call_args.args[0]
    assert result_type == VariableType.NUMBER
    assert result == 5


@pytest.mark.parametrize(
    "variables",
    [
        {"a": (VariableType.IMAGE_CUBE, np.ones((3, 2, 2))), "s": spectrum([1.0, 2.0, 3.0])},
        {"a": (VariableType.IMAGE_BAND, np.ones((2, 2))), "s": (VariableType.NUMBER, 2.0)},
    ],
)
def test_image_expression_still_runs_in_a_subprocess(variables):
    with mock.patch.object(evaluator, "ProcessManager") as process_manager:
        manager = start("a * s", variables)

    process_manager.assert_called_once()
    assert process_manager.call_args.args[0] is evaluator.bandmath_subprocess_entrypoint
    assert manager is process_manager.return_value
    manager.start_task.assert_called_once()


def test_spectrum_evaluation_error_is_reported_not_raised():
    """
    An error during evaluation reaches the status and error callbacks as a
    subprocess failure does, and produces no result.
    """
    succeeded = mock.Mock()
    status = mock.Mock()
    error = mock.Mock()

    with mock.patch.object(evaluator, "ProcessManager") as process_manager:
        manager = start(
            "fail(s1)",
            {"s1": spectrum([1.0, 2.0])},
            functions=FUNCTIONS,
            succeeded_callback=succeeded,
            status_callback=status,
            error_callback=error,
        )

    process_manager.assert_not_called()
    succeeded.assert_not_called()
    error.assert_called_once_with(manager.get_task())
    assert "failing function applied" in str(manager.get_task().get_error())
    kind, payload = status.call_args_list[-1].args[0]
    assert kind == "process_error"
    assert "failing function applied" in payload["traceback"]


def test_in_process_evaluation_works_on_copies_of_its_inputs():
    values = np.array([1.0, 2.0, 3.0])
    succeeded = mock.Mock()
    start("s1", {"s1": (VariableType.SPECTRUM, values)}, succeeded_callback=succeeded)

    [(_, result, _, _)] = succeeded.call_args.args[0]
    np.testing.assert_array_equal(result, values)
    assert not np.shares_memory(result, values)


@pytest.mark.parametrize(
    "var_type",
    [
        VariableType.IMAGE_CUBE,
        VariableType.IMAGE_BAND,
        VariableType.REGION_OF_INTEREST,
        VariableType.BOOLEAN,
        VariableType.STRING,
        VariableType.IMAGE_CUBE_BATCH,
        VariableType.IMAGE_BAND_BATCH,
    ],
)
def test_gate_rejects_any_variable_that_is_not_a_spectrum_or_number(var_type):
    expr_info = get_bandmath_expr_info("s1", {"s1": spectrum([1.0])}, {})
    variables = {"s1": spectrum([1.0]), "n": (VariableType.NUMBER, 2.0), "x": (var_type, None)}
    assert evaluator.is_spectral_only_expression({"s1": variables["s1"], "n": variables["n"]}, expr_info)
    assert not evaluator.is_spectral_only_expression(variables, expr_info)


def test_gate_rejects_an_image_result():
    expr_info = get_bandmath_expr_info("a", {"a": (VariableType.IMAGE_CUBE, np.ones((2, 2, 2)))}, {})
    assert not evaluator.is_spectral_only_expression({"s1": spectrum([1.0])}, expr_info)


def test_in_process_task_refuses_to_start_on_a_thread():
    task = ParallelTaskInProcess(lambda child_conn, return_queue: None, {})
    with pytest.raises(RuntimeError, match="call run"):
        task.start()


@pytest.fixture
def test_model():
    model = WiserTestModel()
    yield model
    model.close_app()


def run_dialog(test_model, expr, variables, functions=None):
    functions = functions or {}
    dialog = mock.MagicMock()
    dialog.exec.return_value = QDialog.Accepted
    dialog.get_expression.return_value = expr
    dialog.get_expression_info.return_value = get_bandmath_expr_info(expr, variables, functions)
    dialog.get_variable_bindings.return_value = variables
    dialog.get_result_name.return_value = "ratio"
    dialog.is_batch_processing_enabled.return_value = False
    dialog.load_results_into_wiser.return_value = True
    test_model.main_window._bandmath_dialog = dialog
    with mock.patch("wiser.gui.app.get_plugin_fns", return_value=functions):
        test_model.main_window.show_bandmath_dialog()
    activity_monitor = test_model.main_window._activity_monitor
    return activity_monitor._get_task_metadata(activity_monitor._next_activity_id - 1)


def test_app_loads_spectrum_result_without_a_subprocess(test_model):
    variables = {"s1": spectrum([2.0, 6.0]), "s2": spectrum([1.0, 3.0])}

    with mock.patch.object(evaluator, "ProcessManager") as process_manager:
        task = run_dialog(test_model, "s1 / s2", variables)

    process_manager.assert_not_called()
    assert task["state"] == "finished"
    assert task["errors"] == []
    assert test_model.app_state.get_running_processes() == {}
    active = test_model.app_state.get_active_spectrum()
    assert active.get_name() == "ratio"
    np.testing.assert_array_equal(active.get_spectrum(), [2.0, 2.0])
    assert "Band math is running" not in test_model.main_window.statusBar().currentMessage()


def test_app_reports_spectrum_evaluation_error_in_activity_monitor(test_model):
    with mock.patch.object(evaluator, "ProcessManager") as process_manager:
        task = run_dialog(test_model, "fail(s1)", {"s1": spectrum([1.0, 2.0])}, functions=FUNCTIONS)

    process_manager.assert_not_called()
    assert task["state"] == "cancelled"
    [message] = task["errors"]
    assert "failing function applied" in message
    assert task["controls"]["view_errors_button"].isEnabled()
    assert test_model.app_state.get_active_spectrum() is None


def test_app_shows_running_status_for_subprocess_job(test_model):
    variables = {
        "a": (VariableType.IMAGE_CUBE, test_model.load_dataset(np.ones((2, 3, 4), dtype=np.float32)))
    }

    with mock.patch.object(
        evaluator, "ProcessManager", return_value=mock.MagicMock(spec=ProcessManager)
    ) as process_manager:
        run_dialog(test_model, "a + 1", variables)

    process_manager.assert_called_once()
    message = test_model.main_window.statusBar().currentMessage()
    assert "Band math is running: a + 1" in message
    assert "Activity Monitor" in message


def test_batch_dialog_runs_a_spectrum_job_in_process(test_model):
    variables = {"s1": spectrum([2.0, 6.0]), "s2": spectrum([1.0, 3.0])}
    job = BandmathBatchJob(
        job_id=0,
        expression="s1 / s2",
        expr_info=get_bandmath_expr_info("s1 / s2", variables, {}),
        variables=variables,
        input_folder="",
        output_folder="",
        load_into_wiser=True,
        result_suffix="ratio",
    )
    dialog = BandMathDialog(test_model.app_state, parent=test_model.main_window)
    dialog._add_batch_job_to_table(job)

    with mock.patch.object(evaluator, "ProcessManager") as process_manager:
        dialog._run_batch_job(job)

    process_manager.assert_not_called()
    assert job.get_process_manager().get_task().get_task_state() == ParallelTaskState.COMPLETED
    assert job.get_btn_start().isEnabled()
    assert not job.get_btn_cancel().isEnabled()
    np.testing.assert_array_equal(test_model.app_state.get_active_spectrum().get_spectrum(), [2.0, 2.0])


RUNNING_TEXT = "Band math is running: a + 1. Progress is in the Activity Monitor."


@pytest.mark.parametrize("outcome", ["succeeded", "error", "cancelled"])
def test_app_running_status_stays_until_subprocess_job_ends(test_model, outcome):
    """
    The running message has no timeout, since starting the subprocess alone can take
    30 s, and is cleared when the job succeeds, fails or is cancelled.
    """
    variables = {
        "a": (VariableType.IMAGE_CUBE, test_model.load_dataset(np.ones((2, 3, 4), dtype=np.float32)))
    }
    status_bar = test_model.main_window.statusBar()

    with (
        patch_process_manager() as process_manager,
        mock.patch.object(status_bar, "showMessage", wraps=status_bar.showMessage) as show_message,
    ):
        run_dialog(test_model, "a + 1", variables)

    show_message.assert_called_once_with(RUNNING_TEXT, 0)
    assert status_bar.currentMessage() == RUNNING_TEXT

    task = process_manager.return_value.get_task()
    getattr(task, outcome).emit(task)

    assert status_bar.currentMessage() == ""


def test_app_job_end_keeps_a_later_status_message(test_model):
    variables = {
        "a": (VariableType.IMAGE_CUBE, test_model.load_dataset(np.ones((2, 3, 4), dtype=np.float32)))
    }
    with patch_process_manager() as process_manager:
        run_dialog(test_model, "a + 1", variables)
    test_model.main_window.show_status_text("Saved project")

    task = process_manager.return_value.get_task()
    task.succeeded.emit(task)

    assert test_model.main_window.statusBar().currentMessage() == "Saved project"


def make_batch_job(test_model, expr, variables, functions):
    job = BandmathBatchJob(
        job_id=0,
        expression=expr,
        expr_info=get_bandmath_expr_info(expr, variables, functions),
        variables=variables,
        input_folder="",
        output_folder="",
        load_into_wiser=True,
        result_suffix="result",
    )
    dialog = BandMathDialog(test_model.app_state, parent=test_model.main_window)
    dialog._add_batch_job_to_table(job)
    return dialog, job


@pytest.fixture
def slot_exceptions():
    """Collect exceptions raised in Qt slots, which PySide reports to ``sys.excepthook``."""
    raised = []
    hook = sys.excepthook
    sys.excepthook = lambda *exc: raised.append(exc[1])
    yield raised
    sys.excepthook = hook


def assert_batch_job_failed(job, message):
    assert job.get_btn_start().isEnabled()
    assert not job.get_btn_cancel().isEnabled()
    assert job.get_progress_bar().format() == "Failed"
    assert job.get_btn_view_errors().isEnabled()
    [(where, error_message, error_traceback)] = job.get_errors()
    assert where == "Whole job"
    assert message in error_message
    assert message in error_traceback


def test_batch_job_failure_in_process_restores_buttons_and_lists_error(test_model, slot_exceptions):
    variables = {"s1": spectrum([1.0, 2.0])}
    dialog, job = make_batch_job(test_model, "fail(s1)", variables, FUNCTIONS)

    with mock.patch("wiser.gui.bandmath_dialog.get_plugin_fns", return_value=FUNCTIONS):
        dialog._run_batch_job(job)

    assert slot_exceptions == []
    assert job.get_process_manager().get_task().get_task_state() == ParallelTaskState.ERROR
    assert_batch_job_failed(job, "failing function applied")


def test_batch_job_failure_in_subprocess_restores_buttons_and_lists_error(test_model, slot_exceptions):
    variables = {
        "a": (VariableType.IMAGE_CUBE, test_model.load_dataset(np.ones((2, 3, 4), dtype=np.float32)))
    }
    dialog, job = make_batch_job(test_model, "a + 1", variables, {})

    with patch_process_manager() as process_manager:
        dialog._run_batch_job(job)
    task = process_manager.return_value.get_task()
    task.started.emit(task)
    assert not job.get_btn_start().isEnabled()
    assert job.get_btn_cancel().isEnabled()

    traceback_text = "Traceback (most recent call last):\n  ...\nOSError: input folder not found\n"
    task.status.emit(["process_error", {"type": "error", "traceback": traceback_text}])
    task.error.emit(task)

    assert slot_exceptions == []
    assert_batch_job_failed(job, "OSError: input folder not found")
