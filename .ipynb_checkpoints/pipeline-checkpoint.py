import json
import os
from pathlib import Path

from aiflow_sdk.client import Client
from aiflow_sdk.dsl import Pipeline



BASE_DIR = str(Path(__file__).parent.absolute())
PIPELINE_ROOT = f"{BASE_DIR}/my_project_compute_volume/dataset/line_seqdata"

# bdp配置
client = Client(
    business_group="jdl-opai-prod",
    cluster="lf2-cluster",
    bdp_market="mart_coo",
    bdp_user="mart_coo_opsai",
    bdp_queue="root.bdp_jmart_coo_union.bdp_jmart_coo_opsai",
    bdp_project_id=106107, 
)

ScriptComponent = client.load_component_from_repo("Script", component_version="4")

#data_download
data_download = (
    ScriptComponent(
        entrypoint="pir_data_simple.py",
        image="jd-train-cn-north-1-inner.jcr.service.jdcloud.com/user/notebook:base-mamba-py310-cpu-niebing3-pir-pre-1.0",
        args=json.dumps(
            [
                "--output_dir",
                f"{PIPELINE_ROOT}/",
            ]
        )
    )
    .with_id("data_download")
    .code_repo_dependency(f"{BASE_DIR}/my_project_compute_volume")
    .resource(cpu=6, mem=60)
)


# moirai-predict
predictor = (
    ScriptComponent(
        entrypoint="process_predict.py",
        #image="jd-train-cn-north-1-inner.jcr.service.jdcloud.com/user/notebook:base-mamba-py310-cpu-zhangyang694-zhangyang694-moirai-train-1.0-1.2",
        image="jd-train-cn-north-1-inner.jcr.service.jdcloud.com/user/notebook:base-mamba-py310-cpu-niebing3-pir-pre-1.0",
        #image="jd-train-cn-north-1-inner.jcr.service.jdcloud.com/user/notebook:base-mamba-py310-cpu-niebing3-pir-pre-1.2",
        args=json.dumps(
            [
                # "--feature_input",
                # f"{PIPELINE_ROOT}/combined_data.csv",
                # "--outputr",
                # f"{PIPELINE_ROOT}/predictions.csv",
            ]
        )
    )
    .with_id("Predictor")
    .code_repo_dependency(f"{BASE_DIR}/my_project_compute_volume")
    .resource(cpu=6, mem=60)
)
predictor.add_upstream_node(data_download)
# data-writer
writer = (
    ScriptComponent(
        entrypoint="data_writer.py",
        image="jd-train-cn-north-1-inner.jcr.service.jdcloud.com/notebook:base-mamba-py36-cpu",
        args=json.dumps(
            [
                "--combined_data_input",
                f"{PIPELINE_ROOT}/combined_data.csv",
                "--result_data_input",
                f"{PIPELINE_ROOT}/predictions.csv",
            ]
        ),
        packages_to_install=json.dumps(["pandas"]),
    )
    .with_id("Writer")
    .code_repo_dependency(f"{BASE_DIR}/my_project_compute_volume")
    .resource(cpu=4, mem=20)
)
writer.add_upstream_node(predictor)

pipeline = Pipeline(
    pipeline_name="pir_compute_volume_pre",
    pipeline_root=PIPELINE_ROOT,
    components=[
        data_download,
        predictor,
        writer
    ],
)

client.run(
    pipeline,
    update=True,
)
