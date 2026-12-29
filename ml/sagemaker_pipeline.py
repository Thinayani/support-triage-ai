"""SageMaker Pipeline definition for the ticket-routing classifier.

    PreprocessTickets -> TrainClassifier -> EvaluateClassifier -> EvaluationGate
        EvaluationGate --pass--> RegisterTriageModel (ModelApprovalStatus=PendingManualApproval)
        EvaluationGate --fail--> EvaluationGateFailed (FailStep, execution ends as Failed)

Requires the SageMaker Python SDK v2 (pinned in requirements-ml.txt).
"""

from __future__ import annotations

import json
from pathlib import Path

from sagemaker.inputs import TrainingInput
from sagemaker.model_metrics import MetricsSource, ModelMetrics
from sagemaker.processing import FrameworkProcessor, ProcessingInput, ProcessingOutput
from sagemaker.sklearn.estimator import SKLearn
from sagemaker.sklearn.model import SKLearnModel
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.conditions import ConditionEquals, ConditionGreaterThanOrEqualTo
from sagemaker.workflow.fail_step import FailStep
from sagemaker.workflow.functions import Join, JsonGet
from sagemaker.workflow.model_step import ModelStep
from sagemaker.workflow.parameters import ParameterFloat, ParameterInteger, ParameterString
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.pipeline_context import PipelineSession
from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.steps import ProcessingStep, TrainingStep

SOURCE_DIR = str(Path(__file__).resolve().parent / "pipeline")
CRITERIA = json.loads((Path(SOURCE_DIR) / "evaluation_criteria.json").read_text())
SKLEARN_VERSION = "1.2-1"


def get_pipeline(*, region: str, role: str, bucket: str, pipeline_name: str,
                 model_package_group: str, git_sha: str = "unknown") -> Pipeline:
    session = PipelineSession(default_bucket=bucket)
    prefix = f"s3://{bucket}/{pipeline_name}"

    # ---- Parameters (overridable per execution) ----
    input_data = ParameterString("InputDataUri", default_value=f"s3://{bucket}/data/raw/")
    processing_instance = ParameterString("ProcessingInstanceType", default_value="ml.t3.medium")
    training_instance = ParameterString("TrainingInstanceType", default_value="ml.m5.large")
    max_features = ParameterInteger("MaxFeatures", default_value=20000)
    c_param = ParameterFloat("C", default_value=4.0)
    baseline = ParameterFloat("BaselineMacroF1", default_value=0.0)

    # ---- 1. Preprocess ----
    processor = FrameworkProcessor(
        estimator_cls=SKLearn, framework_version=SKLEARN_VERSION, role=role,
        instance_type=processing_instance, instance_count=1,
        base_job_name=f"{pipeline_name}-prep", sagemaker_session=session,
    )
    step_prep = ProcessingStep(
        name="PreprocessTickets",
        step_args=processor.run(
            code="preprocess.py", source_dir=SOURCE_DIR,
            inputs=[ProcessingInput(source=input_data, destination="/opt/ml/processing/input")],
            outputs=[
                ProcessingOutput(output_name="train", source="/opt/ml/processing/train"),
                ProcessingOutput(output_name="validation", source="/opt/ml/processing/validation"),
                ProcessingOutput(output_name="test", source="/opt/ml/processing/test"),
            ],
        ),
    )

    # ---- 2. Train ----
    estimator = SKLearn(
        entry_point="train.py", source_dir=SOURCE_DIR, framework_version=SKLEARN_VERSION,
        py_version="py3", role=role, instance_type=training_instance, instance_count=1,
        base_job_name=f"{pipeline_name}-train", output_path=f"{prefix}/models",
        hyperparameters={"max-features": max_features, "c": c_param, "git-sha": git_sha},
        metric_definitions=[{"Name": "validation:macro_f1", "Regex": "validation:macro_f1=([0-9\\.]+)"}],
        sagemaker_session=session,
    )
    outputs = step_prep.properties.ProcessingOutputConfig.Outputs
    step_train = TrainingStep(
        name="TrainClassifier",
        step_args=estimator.fit(inputs={
            "train": TrainingInput(outputs["train"].S3Output.S3Uri, content_type="text/csv"),
            "validation": TrainingInput(outputs["validation"].S3Output.S3Uri, content_type="text/csv"),
        }),
    )

    # ---- 3. Evaluate ----
    evaluation_report = PropertyFile(name="EvaluationReport", output_name="evaluation", path="evaluation.json")
    eval_processor = FrameworkProcessor(
        estimator_cls=SKLearn, framework_version=SKLEARN_VERSION, role=role,
        instance_type=processing_instance, instance_count=1,
        base_job_name=f"{pipeline_name}-eval", sagemaker_session=session,
    )
    step_eval = ProcessingStep(
        name="EvaluateClassifier",
        step_args=eval_processor.run(
            code="evaluate.py", source_dir=SOURCE_DIR,
            inputs=[
                ProcessingInput(source=step_train.properties.ModelArtifacts.S3ModelArtifacts,
                                destination="/opt/ml/processing/model"),
                ProcessingInput(source=outputs["test"].S3Output.S3Uri, destination="/opt/ml/processing/test"),
            ],
            outputs=[ProcessingOutput(output_name="evaluation", source="/opt/ml/processing/evaluation")],
            arguments=["--baseline-macro-f1", baseline.to_string()],
        ),
        property_files=[evaluation_report],
    )

    # ---- 4a. Register (only reachable if the gate passes) ----
    eval_s3 = step_eval.properties.ProcessingOutputConfig.Outputs["evaluation"].S3Output.S3Uri
    model_metrics = ModelMetrics(model_statistics=MetricsSource(
        s3_uri=Join(on="/", values=[eval_s3, "evaluation.json"]), content_type="application/json"))
    model = SKLearnModel(
        model_data=step_train.properties.ModelArtifacts.S3ModelArtifacts, role=role,
        entry_point="inference.py", source_dir=SOURCE_DIR, framework_version=SKLEARN_VERSION,
        py_version="py3", sagemaker_session=session,
    )
    step_register = ModelStep(
        name="RegisterTriageModel",
        step_args=model.register(
            content_types=["application/json"], response_types=["application/json"],
            inference_instances=["ml.t2.medium", "ml.m5.large"], transform_instances=["ml.m5.large"],
            model_package_group_name=model_package_group,
            approval_status="PendingManualApproval",  # a human must approve before CI/CD can deploy
            model_metrics=model_metrics,
            description=f"Ticket router; git {git_sha}; criteria v{CRITERIA['version']}",
            customer_metadata_properties={"git_sha": git_sha, "criteria_version": CRITERIA["version"]},
        ),
    )

    # ---- 4b. Fail ----
    step_fail = FailStep(
        name="EvaluationGateFailed",
        error_message=Join(on=" ", values=[
            "Model rejected by evaluation gate (criteria v" + CRITERIA["version"] + "). macro_f1 =",
            JsonGet(step_name=step_eval.name, property_file=evaluation_report, json_path="metrics.macro_f1"),
            "- see evaluation.json for failed checks. Model NOT registered.",
        ]),
    )

    # ---- 4. Gate ----
    gate_passed = ConditionEquals(
        left=JsonGet(step_name=step_eval.name, property_file=evaluation_report, json_path="gate.passed"),
        right=1,
    )
    # Headline threshold repeated explicitly so it is visible in the Studio pipeline graph.
    macro_f1_ok = ConditionGreaterThanOrEqualTo(
        left=JsonGet(step_name=step_eval.name, property_file=evaluation_report, json_path="metrics.macro_f1"),
        right=CRITERIA["thresholds"]["macro_f1"]["min"],
    )
    step_gate = ConditionStep(
        name="EvaluationGate", conditions=[gate_passed, macro_f1_ok],
        if_steps=[step_register], else_steps=[step_fail],
    )

    return Pipeline(
        name=pipeline_name,
        parameters=[input_data, processing_instance, training_instance, max_features, c_param, baseline],
        steps=[step_prep, step_train, step_eval, step_gate],
        sagemaker_session=session,
    )
