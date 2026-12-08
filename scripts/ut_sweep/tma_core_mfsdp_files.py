"""Core 0.20.1 MFSDP test sources whose ordinary allocator usage was checked."""

ORDINARY_FILES = {
    f"tests/unit_tests/distributed/mfsdp_v2/{name}": digest
    for name, digest in (
        (
            "test_annotation.py",
            "dd919394c9e0f51fd0ea379aae974d6cbb110cde562e3834d946332e8076fa5c",
        ),
        (
            "test_checkpoint.py",
            "2dd9f2f9d3ea0de0a6032f51d59b6b308ed56f5b4174286291e95cfe465978ad",
        ),
        (
            "test_context.py",
            "684aaf913b8f95cb71023622afdf1fc50a52a4c78cb79ffc033735409459a2be",
        ),
        (
            "test_expert_parallel.py",
            "826a0c6f9d41077894a28d302180ac49975f09ab277e32a6001671b30164cb93",
        ),
        (
            "test_fully_shard.py",
            "3cb3e53d64dec5570a59546ba8ad7bbd45cdee7d5be2c174733ccdea63c9153d",
        ),
        (
            "test_gather_scatter.py",
            "821f4e097e2d7dbf7fdface22aea837ba2a808d76889320b0c59eb8578d26943",
        ),
        (
            "test_layout.py",
            "52f8fce067e5afbffce62b34bf9c1bd45b1ac4c3cef88956a05c1acabd5b0613",
        ),
        (
            "test_memory.py",
            "e4311962c56ec54c96374a8b8d6d754190fb227e5395d2a0bc3d92ee6f0c941c",
        ),
        (
            "test_optimizer.py",
            "f57b4b49f75cff5ad40c6386a84fff6e04c6fd55f25cb6d7097cd495a56306a2",
        ),
        (
            "test_owner_planning.py",
            "5acfed0f12f26485357d06dd02bb06eea5f7b921dfc94e18d931df70bb8adf4f",
        ),
        (
            "test_parameter.py",
            "d9e8c2c16160e5e5c103eb4df68a78264f0b689deb12737adfc2c7f168dedccc",
        ),
        (
            "test_pipeline_parallel.py",
            "08c4e66fea5b693f6885e5be73709aee289b01b4202e6bdc2a20b1ad25cd1908",
        ),
        (
            "test_quantization.py",
            "5d6051160dc8ad25cb58cda9bb30ca529d03c21c25eed5294ea4ab44db016213",
        ),
        (
            "test_quantized_dbuffer.py",
            "1342a9f2620368cc25520a19bef2a814d5586360239dcddfba99c59492c7d9bc",
        ),
    )
}
GRAPH_FILE = "tests/unit_tests/distributed/mfsdp_v2/test_cuda_graph.py"
GRAPH_HASH = "ed4f8e0278309be11ae399240cbd9b4588e809955b395365129e12f06af92de2"
DBUFFER_FILE = "tests/unit_tests/distributed/mfsdp_v2/test_dbuffer.py"
DBUFFER_HASH = "cf8950df0e73d1ecc96cc445dd7a387b3623920c0c37bdaaa1a331ab776172cb"
OVERLAP_FILE = "tests/unit_tests/distributed/mfsdp_v2/test_overlap.py"
OVERLAP_HASH = "1e5a53bc23be3db1c5d42d347620f903ad1e792ce5260dc4761afde32c79c2fd"
MCORE_FILE = "tests/unit_tests/distributed/mfsdp_v2/test_mcore_adapter.py"
MCORE_HASH = "f50272bfb4fc8aedc3b26ac62abe6efe28da85083a0cf7f930fcca1d414ab0ca"
ALLOCATOR_TEST_FILES = frozenset(
    (*ORDINARY_FILES, GRAPH_FILE, DBUFFER_FILE, OVERLAP_FILE, MCORE_FILE)
)
